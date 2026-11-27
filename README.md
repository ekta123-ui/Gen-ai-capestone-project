# DocuMind: Chat with Your Documents (RAG) | GenAI Capstone

A Streamlit app that answers questions about uploaded `.txt`, `.md` and `.pdf` files using
Retrieval-Augmented Generation, with cited sources and a built-in retrieval evaluation.

## Run
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Optional: paste an Anthropic API key in the sidebar (or set `ANTHROPIC_API_KEY`) for LLM answers.
Without a key the app runs in offline extractive mode.

## Test
```bash
python -m pytest -q
```

## Structure
```
app.py            Streamlit UI (chat, evaluation, about tabs)
rag/loader.py     txt / md / pdf -> text
rag/chunker.py    overlapping word-window chunking
rag/retriever.py  TF-IDF + cosine similarity retrieval
rag/llm.py        Claude answer generation + offline fallback
rag/evaluate.py   hit@k and MRR
sample_docs/      demo documents + evaluation questions
tests/            pytest suite
report/           capstone report (.docx)
```
