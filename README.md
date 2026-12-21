# ResearchFlow

**Find research papers, ask questions about a selected PDF, and check the passages behind each answer.**

ResearchFlow is a Streamlit app for reading and comparing research papers. Import a paper from arXiv or upload a text-based PDF. You can switch between documents, generate study notes, and translate passages into 15 languages.

## Try it

1. In **Discover**, search for `Attention Is All You Need` or paste `1706.03762`. Import the paper.
2. In **Chat**, select the paper and ask “How does multi-head attention work?” Expand **View retrieved context** to check the supporting passages.
3. Ask “What is this paper about?” for a quick overview, or “Summarise the whole PDF in detail” for section-by-section notes.
4. In **Translate**, paste a passage and select a language in the sidebar. You can also simplify it into plain English or download the translation.
5. In **Library**, upload a second PDF and select **Process Paper**. Switch documents in Chat to start a fresh conversation.

## Run locally

The app was developed with Python 3.13. You’ll need Git, a [Groq API key](https://console.groq.com/keys), and an internet connection for the initial embedding model download and external services.

### macOS or Linux

```bash
git clone https://github.com/Jalp1204/ResearchFlow.git
cd ResearchFlow
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp -n .env.example .env
```

### Windows PowerShell

```powershell
git clone https://github.com/Jalp1204/ResearchFlow.git
Set-Location ResearchFlow
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

### Configure and start

Open the local `.env` file and replace the placeholder with your key. Keep `.env.example` free of credentials.

```dotenv
GROQ_API_KEY=your_groq_api_key_here
```

```bash
python -m streamlit run app.py
```

Open the local URL printed in the terminal, usually [localhost:8501](http://localhost:8501). The first paper may take longer to process while MiniLM downloads.

## How it works

### Document Q&A

ResearchFlow uses retrieval-augmented generation (RAG). PyMuPDF extracts the text, LangChain splits it into overlapping passages, and MiniLM turns each passage into a 384-dimensional vector. ChromaDB stores each vector alongside its text, source and import ID.

When you ask a question, the app filters by the selected document’s ID before ranking passages by cosine similarity. Groq receives the question and retrieved text. If the average similarity is below 0.25, the app asks for a more specific question.

### Summaries

| Mode | How passages are selected | Best for |
| --- | --- | --- |
| Quick overview | Samples up to nine passages across the document | Deciding whether to read a paper |
| Detailed summary | Processes all indexed passages in order, in batches | Preparing study notes |

Detailed summaries can use several Groq requests. Both modes can omit details, so check important claims against the original PDF.

### Search and recommendations

Search accepts paper titles, keywords, modern arXiv IDs and arXiv links. You can narrow results by author. Title searches prioritize exact matches and can fall back to keywords.

For recommendations, ResearchFlow suggests a query from the abstract or extracted text. You can edit it under **Advanced search**. The app retrieves up to 50 candidates, filters duplicates, and ranks titles and abstracts by embedding similarity. It displays up to five results.

A score of 80% represents a cosine similarity of 0.80. It does not measure accuracy or research quality.

## Technology

| Component | Implementation |
| --- | --- |
| Interface | Streamlit |
| PDF extraction | PyMuPDF |
| Text splitting and model integration | LangChain |
| Embeddings | Sentence Transformers · `all-MiniLM-L6-v2` |
| Vector storage | ChromaDB |
| Generation | Groq API · `openai/gpt-oss-20b` by default, with `openai/gpt-oss-120b` as an option |
| Paper discovery and ranking | arXiv API and scikit-learn cosine similarity |

## Supported translation languages

Arabic, Bengali, Chinese, Dutch, French, German, Gujarati, Hindi, Italian, Japanese, Korean, Portuguese, Russian, Spanish and Turkish.

Translation quality varies by language. Check technical terms, formulas and numerical results before reuse.

## Project structure

| Path | Purpose |
| --- | --- |
| `app.py` | Streamlit entry point and tab navigation |
| `core/pdf_loader.py`, `core/chunker.py` | PDF extraction and passage splitting |
| `core/embedder.py`, `core/vector_store.py`, `core/retriever.py` | Embeddings, storage and retrieval |
| `core/translator.py` | Groq integration for Q&A, translation and simplification |
| `core/arxiv_client.py` | Search, downloads and recommendation ranking |
| `ui/` | Sidebar, Library, Discover, Chat and Translate views |
| `data/uploads/`, `data/chroma_db/` | Local runtime files excluded from the current Git index |
| `.env.example`, `requirements.txt` | Configuration template and Python dependencies |

## Deployment and privacy

To try [Streamlit Community Cloud](https://share.streamlit.io/), select `Jalp1204/ResearchFlow`, branch `main`, and entry point `app.py`. Configure the key in the app’s secrets settings.

```toml
GROQ_API_KEY = "your_groq_api_key_here"
```

Verify model downloads, memory usage and API access on the host before sharing a deployment.

- Use public documents. Search queries go to arXiv. Groq processes text for answers, summaries, translation and simplification.
- **Reset session** clears the current session. Indexed text and embeddings can remain on disk.
- Chat filters by document ID. The app has no account-level access controls, and translation context has not been verified for multi-user isolation. Review storage, access controls and API quotas before public deployment.
- Scanned PDFs may require OCR before upload.


## License

The original project identifies its license as MIT.
