"""DocuMind - chat with your documents (RAG) | GenAI Capstone (Streamlit)."""
import json
import pathlib
import streamlit as st
from rag.chunker import chunk_text
from rag.evaluate import evaluate
from rag.llm import generate
from rag.loader import load_text
from rag.retriever import Retriever

SAMPLE = pathlib.Path(__file__).parent / "sample_docs"

st.set_page_config(page_title="DocuMind", page_icon="📚", layout="wide")
st.title("📚 DocuMind: chat with your documents")
st.caption("Retrieval-Augmented Generation: answers are grounded in your files and cited.")

with st.sidebar:
    st.header("Settings")
    api_key = st.text_input("Anthropic API key (optional)", type="password",
                            help="Leave empty to run in offline extractive mode.")
    model = st.text_input("Model", "claude-sonnet-5-5")
    size = st.slider("Chunk size (words)", 60, 300, 120, 10)
    overlap = st.slider("Chunk overlap (words)", 0, 80, 30, 5)
    k = st.slider("Passages retrieved (k)", 1, 8, 4)
    use_sample = st.checkbox("Include sample documents", value=True)
    files = st.file_uploader("Upload .txt / .md / .pdf", type=["txt", "md", "pdf"],
                             accept_multiple_files=True)

if overlap >= size:
    st.sidebar.error("Overlap must be smaller than chunk size.")
    st.stop()

docs = {}
if use_sample:
    for p in sorted(SAMPLE.glob("*.txt")):
        docs[p.name] = p.read_text()
for f in files or []:
    docs[f.name] = load_text(f.name, f.getvalue())

if not docs:
    st.info("Upload a document or enable the sample documents to begin.")
    st.stop()


@st.cache_resource(show_spinner="Indexing documents...")
def build_index(items: tuple, size: int, overlap: int):
    chunks = []
    for name, text in items:
        chunks += chunk_text(name, text, size, overlap)
    return Retriever(chunks) if chunks else None


retriever = build_index(tuple(sorted(docs.items())), size, overlap)
if retriever is None:
    st.warning("The documents contained no readable text.")
    st.stop()

tab_chat, tab_eval, tab_about = st.tabs(["💬 Chat", "📊 Evaluation", "ℹ️ About"])

with tab_chat:
    st.write(f"Indexed **{len(docs)}** document(s) into **{len(retriever.chunks)}** chunks.")
    if "history" not in st.session_state:
        st.session_state.history = []
    for turn in st.session_state.history:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
    q = st.chat_input("Ask a question about your documents")
    if q:
        st.session_state.history.append({"role": "user", "content": q})
        with st.chat_message("user"):
            st.markdown(q)
        hits = retriever.search(q, k=k)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer, mode = generate(q, hits, api_key or None, model)
            st.markdown(answer)
            st.caption(f"Mode: {'Claude' if mode == 'claude' else 'offline extractive'}")
            with st.expander("Sources"):
                for i, h in enumerate(hits, 1):
                    st.markdown(f"**[{i}] {h.chunk.doc}** (score {h.score:.2f})")
                    st.write(h.chunk.text)
        st.session_state.history.append({"role": "assistant", "content": answer})
    if st.button("Clear chat"):
        st.session_state.history = []
        st.rerun()

with tab_eval:
    st.write("Retrieval quality on the bundled sample questions (hit@k and MRR).")
    if st.button("Run evaluation"):
        cases = json.loads((SAMPLE / "eval_cases.json").read_text())
        cases = [c for c in cases if c["doc"] in docs]
        if not cases:
            st.warning("Enable the sample documents to run the evaluation.")
        else:
            res = evaluate(retriever, cases, k=min(k, 3))
            c1, c2, c3 = st.columns(3)
            c1.metric("Cases", res["cases"])
            c2.metric("Hit@3", f"{res['hit@3']:.0%}")
            c3.metric("MRR", f"{res['mrr']:.2f}")

with tab_about:
    st.markdown("""
**Pipeline:** load → chunk (overlapping windows) → TF-IDF index → retrieve top-k →
prompt Claude with numbered context → cited answer.
Without an API key the app falls back to an extractive answer so it always runs.
""")
