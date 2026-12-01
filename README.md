# DocuMind: Chat with Your Documents (RAG)

DocuMind is a Streamlit app for asking questions about uploaded `.txt`, `.md` and
`.pdf` files. It retrieves passages locally, answers with citations, and includes
retrieval evaluation. TF-IDF and extractive answers work without an API key.

## Run

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

In PowerShell, if script activation is restricted, use `.venv\Scripts\activate.bat`
from Command Prompt instead.

## Chat and privacy

- Add an Anthropic key as `ANTHROPIC_API_KEY` in the environment or Streamlit
  secrets (`.streamlit/secrets.toml`); otherwise the sidebar can accept it for
  this session. Keys are never printed or shown as plain text.
- In Claude mode, retrieved document passages are sent to Anthropic. In offline
  mode, retrieval and extractive answer generation stay local.
- Follow-up retrieval includes the preceding user question as context. Start a
  separate conversation with **New chat** and download cited turns with
  **Export chat**.
- Answers are AI-generated and must be checked against their cited source text.
- The document manager reports word/chunk counts and supports removal and
  re-indexing. Scanned PDFs need OCR or a text-enabled PDF before ingestion.

## Retrieval and evaluation

The default retriever is TF-IDF. To enable the optional sentence-embedding
retriever, install `sentence-transformers` separately:

```powershell
pip install sentence-transformers
```

Its `all-MiniLM-L6-v2` model must already be cached locally; DocuMind does not
download the model while indexing. Evaluation accepts a JSON array with a
`question`, `doc`, and `keyword` string in each case. The evaluation tab compares
retrieval with a keyword baseline and reports hit@1, hit@3, MRR, per-case results,
CSV export, and metrics across chunk sizes.

## Test

```powershell
python -m pytest -q
```

The tests use local sample data and do not call external APIs.

## Structure

```text
app.py             Streamlit UI
rag/chat.py        Follow-up context, source highlighting, chat export
rag/chunker.py     Overlapping word-window chunking and document statistics
rag/evaluate.py    Evaluation metrics, validation, and chunk-size comparison
rag/index.py       Retriever/index construction
rag/loader.py      txt / md / pdf -> text
rag/retriever.py   TF-IDF and optional local sentence embeddings
rag/llm.py         Claude streaming + offline extractive fallback
sample_docs/       Demo documents + evaluation questions
tests/             pytest suite
```
