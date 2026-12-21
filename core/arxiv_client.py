import re
from collections import Counter
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
import arxiv
import httpx
import tempfile
import os
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

class ArxivClient:
    """
    Handles everything related to arXiv:
    1. Searching papers by keyword
    2. Downloading PDFs directly from arXiv
    3. Recommending similar papers based on uploaded paper
    """

    def __init__(self, embedder=None):
        """
        embedder: optional Embedder instance for recommendations
        If not provided, recommendations won't work but search will
        """
        self.client = arxiv.Client()
        self.embedder = embedder

    def find_papers(self, query: str, author: str = "", limit: int = 10):
        """Route interactive searches separately from recommendation queries."""
        query = " ".join(query.split())
        author = " ".join(author.replace('"', ' ').split())
        if not query:
            return []
        match = re.fullmatch(
            r"(?:(?:https?://)?(?:www\.)?arxiv\.org/(?:abs|pdf|html)/|arxiv:\s*)?"
            r"(\d{4}\.\d{4,5}(?:v\d+)?)(?:\.pdf)?/?(?:[?#].*)?", query, re.I)
        if match:
            rows = self.search("", max_results=1, paper_id=match[1].lower())
            return [row for row in rows if not author or any(
                author.casefold() in str(a).casefold() for a in row["paper_obj"].authors)]
        if query.lower().startswith(("http:", "https:", "arxiv:")):
            raise ValueError("Use an arXiv link or an ID such as 1706.03762.")

        def filtered(expr):
            return f'({expr}) AND au:"{author}"' if author else expr

        if re.search(r'(?i)\b(?:ti|au|abs|cat|all|co|jr|rn|id):', query):
            return self.search(filtered(query), max_results=limit)

        title = " ".join(query.replace('"', ' ').split())
        if not title:
            return []
        rows = self.search(filtered(f'ti:"{title}"'), max_results=limit)
        def exact(row):
            return " ".join(row["title"].split()).casefold() == title.casefold()
        if any(map(exact, rows)):
            return sorted(rows, key=lambda row: not exact(row))[:limit]

        words = [w for w in re.findall(r"\w+", title.lower())
                 if w not in ENGLISH_STOP_WORDS][:6]
        if words and len(rows) < limit:
            expression = " AND ".join(f'all:"{w}"' for w in dict.fromkeys(words))
            extra = self.search(filtered(expression), max_results=limit)
            seen = {row["arxiv_id"] for row in rows}
            rows.extend(row for row in extra if row["arxiv_id"] not in seen)
        return rows[:limit]

    def search(self, query: str, max_results: int = 10, *, paper_id=None) -> list[dict]:
        """
        Searches arXiv for papers matching the query.
        Returns list of paper dicts with metadata.
        """
        print(f"Searching arXiv for: '{query}'")

        search = arxiv.Search(
            query=query,
            id_list=[paper_id] if paper_id else [],
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance
        )

        results = []
        for paper in self.client.results(search):
            results.append({
                "title": paper.title,
                "authors": ", ".join(a.name for a in paper.authors[:3]) +
                           (" et al." if len(paper.authors) > 3 else ""),
                "abstract": paper.summary,
                "published": paper.published.strftime("%Y-%m-%d"),
                "arxiv_id": paper.entry_id.split("/")[-1],
                "pdf_url": paper.pdf_url,
                "categories": ", ".join(paper.categories[:2]),
                "paper_obj": paper  # keep original object for downloading
            })

        print(f"Found {len(results)} papers")
        return results

    def download_pdf(self, paper_dict: dict, save_dir: str = "./data/uploads") -> str:
        """
        Downloads a paper PDF from arXiv.
        Returns the local file path where it was saved.
        """
        os.makedirs(save_dir, exist_ok=True)

        arxiv_id = paper_dict["arxiv_id"]
        # Clean ID for filename (remove version like v1, v2)
        clean_id = arxiv_id.replace("/", "_")
        save_path = os.path.join(save_dir, f"{clean_id}.pdf")

        # Skip download if already exists
        if os.path.exists(save_path):
            print(f"PDF already exists: {save_path}")
            return save_path

        print(f"Downloading PDF: {paper_dict['title'][:50]}...")

        # Use the paper object to download
        paper_obj = paper_dict["paper_obj"]
        paper_obj.download_pdf(dirpath=save_dir, filename=f"{clean_id}.pdf")

        print(f"Downloaded to: {save_path}")
        return save_path

    def get_recommendations(
        self,
        uploaded_paper_text: str,
        query_keywords: str,
        top_n: int = 5,
        candidate_pool: int = 20,
        source_title: str = "",
        source_id: str = ""
    ) -> list[dict]:
        """
        Recommends papers similar to the uploaded paper.

        How it works:
        1. Extract keywords from uploaded paper
        2. Search arXiv for candidate papers using those keywords
        3. Embed the uploaded paper + all candidate abstracts
        4. Rank candidates by cosine similarity
        5. Return top N most similar

        uploaded_paper_text: clean text from the uploaded PDF
        query_keywords: keywords to search arXiv (auto-generated or user provided)
        top_n: how many recommendations to return
        candidate_pool: how many arXiv papers to fetch as candidates
        """
        if self.embedder is None:
            raise RuntimeError("Embedder required for recommendations")

        print(f"Finding recommendations for uploaded paper...")

        if not query_keywords.strip():
            raise ValueError("Enter a topic query first.")
        candidates = []
        seen = set()
        normalize = lambda value: re.sub(r"[^a-z0-9]", "", value.lower())
        base_id = lambda value: re.sub(r"v[0-9]+$", "", value)
        for item in self.search(query_keywords, max_results=candidate_pool):
            title = normalize(item["title"])
            if (title in seen or (source_title and title == normalize(source_title))
                    or (source_id and base_id(item["arxiv_id"]) == base_id(source_id))):
                continue
            seen.add(title)
            candidates.append(item)
        if not candidates or top_n < 1:
            return []

        paper_embedding = np.array(
            self.embedder.embed_single(source_title + " " + uploaded_paper_text[:2000])
        ).reshape(1, -1)
        abstracts = [c["title"] + " " + c["abstract"] for c in candidates]
        candidate_embeddings = np.array(
            self.embedder.embed_texts(abstracts)
        )

        # Step 4: Compute cosine similarity between uploaded paper
        # and each candidate
        similarities = cosine_similarity(paper_embedding, candidate_embeddings)[0]

        # Step 5: Rank by similarity
        ranked_indices = np.argsort(similarities)[::-1]  # descending order

        recommendations = []
        for idx in ranked_indices[:top_n]:
            candidate = candidates[idx].copy()
            candidate["similarity_score"] = round(float(similarities[idx]), 4)
            candidate["similarity_pct"] = round(float(similarities[idx]) * 100, 1)
            recommendations.append(candidate)

        print(f"Top recommendation: {recommendations[0]['title'][:50]} ({recommendations[0]['similarity_pct']}%)")
        return recommendations

    @staticmethod
    def abstract_text(text):
        # Older imports only have extracted PDF text.
        parts = re.split(r"(?i)\babstract\b", text[:6000], maxsplit=1)
        body = re.split(r"(?i)\bintroduction\b", parts[-1], maxsplit=1)[0]
        return body.strip()[:2000] or text[:2000]

    def extract_keywords(self, text: str) -> str:
        """Propose an editable query requiring two topical terms."""
        ignore = ENGLISH_STOP_WORDS.union(
            "paper propose proposed method results using based model models show page".split()
        )
        words = re.findall(r"[a-z][a-z-]{3,}", text.lower())
        terms = [w for w, _ in Counter(w for w in words if w not in ignore).most_common(5)]
        fields = [f'(ti:"{w}" OR abs:"{w}")' for w in terms]
        if len(fields) < 2:
            return "".join(fields)
        return fields[0] + " AND (" + " OR ".join(fields[1:]) + ")"
