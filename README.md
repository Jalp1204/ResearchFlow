# ResearchFlow

Find papers on arXiv, read a PDF with a question in mind, and inspect the passages used to answer it. ResearchFlow is a Streamlit prototype for local use.

Adapted from [aryan-65548/ResearchFlow](https://github.com/aryan-65548/ResearchFlow). The original implementation includes the PDF pipeline, Groq integration, translation and arXiv tools. This version adds document-scoped chat, sampled overviews, title and ID lookup, revised candidate ranking and a separate discovery tab.

## Quick start

Use Python 3.13, the version used for local development. From a macOS or Linux terminal run

```bash
git clone https://github.com/Jalp1204/ResearchFlow.git
cd ResearchFlow
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp -n .env.example .env
```

Add your [Groq key](https://console.groq.com/keys) to the local `.env` file. Keep credentials out of Git. Start the app with

```bash
python -m streamlit run app.py
```

Open the local URL printed in the terminal. First use downloads the MiniLM embedding model. The default generation model is `openai/gpt-oss-20b`. Availability depends on your Groq account.

## Try it

1. **Discover** — Search for `Attention Is All You Need` or `1706.03762`. Check the authors before importing. Choose Recommendations to rank related papers. Advanced search lets you override the suggested query.
2. **Library** — Upload a second, unrelated text PDF and click Process Paper.
3. **Chat** — Choose one document, ask a specific question and expand the retrieved context. Switch documents and check the source labels again. “What is this document about?” samples up to nine passages spanning the selected document.
4. **Translate** — Select a target language and translate or simplify a passage. Verify technical terms, numbers and units against the source.

## How retrieval works

PyMuPDF extracts text. LangChain splits it into overlapping passages. Sentence Transformers encodes each passage with all-MiniLM-L6-v2. ChromaDB stores the vectors, text and import ID. Chat filters by that ID before ranking passages by cosine similarity. Groq receives the question and selected passages. A low average similarity can cause the app to decline a question before generation.

Recommendations use an arXiv keyword search to collect up to 50 candidates, then rank titles and abstracts by embedding similarity. The displayed percentage is cosine similarity multiplied by 100. It does not measure answer accuracy or guarantee relevance.

## Limits and data handling

- Use public documents. Queries go to arXiv and generation sends text to Groq. Translation context has not been verified for multi-user isolation.
- ChromaDB persists under `data/chroma_db/`. Reset session clears session state but leaves stored data on disk. Reimporting a file can create additional vectors. Use distinct filenames within a session.
- This prototype has no account-level access controls. Review storage, isolation and API usage limits before hosting it for others.
- Summaries sample the document and may omit details. Verify citations against the PDF. Scanned documents may require OCR.

## License

The upstream README identifies the license as MIT. See the [original repository](https://github.com/aryan-65548/ResearchFlow) for attribution and licensing details.
