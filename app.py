"""DocuMind - chat with your documents (RAG) | GenAI Capstone."""
from __future__ import annotations

import hashlib
import importlib.util
import csv
import io
import os
import pathlib

import streamlit as st

from rag.chat import export_chat, highlight_terms, rewrite_followup
from rag.chunker import chunk_text, document_stats
from rag.evaluate import (
    evaluate,
    evaluate_chunk_sizes,
    evaluate_keyword_baseline,
    validate_eval_cases,
)
from rag.index import create_index
from rag.llm import extractive_answer, stream_answer
from rag.loader import load_text
from rag.retriever import Retriever, SentenceEmbeddingRetriever

SAMPLE = pathlib.Path(__file__).parent / "sample_docs"
NOT_FOUND = "I could not find an answer to that in the uploaded documents."

st.set_page_config(page_title="DocuMind", page_icon="📚", layout="wide")
st.markdown(
    """
    <style>
    :root {
        --dm-ink: #17243b;
        --dm-muted: #607087;
        --dm-line: #e4eaf2;
        --dm-blue: #3158a6;
        --dm-teal: #167f83;
    }
    .stApp { background: #f5f7fb; color: var(--dm-ink); }
    .block-container { max-width: 1440px; padding-top: 1.8rem; padding-bottom: 3rem; }
    [data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid var(--dm-line);
    }
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid var(--dm-line);
        border-radius: 12px;
        padding: 0.9rem 1rem;
    }
    [data-testid="stMetricLabel"] { color: var(--dm-muted); }
    .stTabs [data-baseweb="tab-list"] { gap: 0.6rem; }
    .stTabs [data-baseweb="tab"] {
        height: 3rem;
        padding: 0 1rem;
        border-radius: 9px 9px 0 0;
        font-weight: 600;
    }
    .stButton > button, .stDownloadButton > button {
        border-radius: 9px;
        font-weight: 600;
        min-height: 2.6rem;
    }
    .dm-hero {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1.5rem;
        margin: 0.2rem 0 1.5rem;
        padding: 1.8rem 2rem;
        border: 1px solid #dfe7f3;
        border-radius: 18px;
        background: linear-gradient(120deg, #ffffff 0%, #edf4ff 100%);
        box-shadow: 0 8px 26px rgba(30, 55, 90, 0.06);
    }
    .dm-eyebrow {
        color: var(--dm-blue);
        font-size: 0.75rem;
        font-weight: 750;
        letter-spacing: 0.12em;
        text-transform: uppercase;
    }
    .dm-title {
        margin: 0.25rem 0;
        color: var(--dm-ink);
        font-size: clamp(2rem, 4vw, 2.8rem);
        font-weight: 750;
        letter-spacing: -0.045em;
        line-height: 1.15;
    }
    .dm-description { margin: 0; color: var(--dm-muted); font-size: 1rem; }
    .dm-workflow {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.45rem;
        margin-top: 1rem;
        color: #425570;
        font-size: 0.82rem;
        font-weight: 650;
    }
    .dm-step {
        padding: 0.33rem 0.65rem;
        border: 1px solid #dce5f1;
        border-radius: 999px;
        background: #ffffff;
    }
    .dm-arrow { color: #8a9ab0; }
    .dm-status {
        min-width: 190px;
        padding: 1rem;
        border: 1px solid #dfe7f3;
        border-radius: 12px;
        background: rgba(255, 255, 255, 0.85);
    }
    .dm-status-label {
        display: inline-block;
        padding: 0.3rem 0.6rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 750;
        letter-spacing: 0.04em;
    }
    .dm-status-offline { color: #136a5b; background: #e5f5ee; }
    .dm-status-claude { color: #3158a6; background: #e8efff; }
    .dm-status-note { margin: 0.6rem 0 0; color: var(--dm-muted); font-size: 0.8rem; }
    @media (max-width: 700px) {
        .block-container { padding: 1rem 0.8rem 2rem; }
        .dm-hero { align-items: stretch; flex-direction: column; padding: 1.25rem; }
        .dm-status { min-width: 0; }
        .stTabs [data-baseweb="tab"] { padding: 0 0.55rem; font-size: 0.86rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Settings")
    st.subheader("Answer generation")
    try:
        configured_key = st.secrets.get("ANTHROPIC_API_KEY", "")
    except (FileNotFoundError, KeyError):
        configured_key = ""
    api_key = configured_key or os.getenv("ANTHROPIC_API_KEY", "")
    if not api_key:
        api_key = st.text_input(
            "Anthropic API key (optional)", type="password",
            help="Leave empty to run in offline extractive mode.",
        )
    model = st.text_input("Model", "claude-sonnet-5-5")
    st.divider()
    st.subheader("Retrieval controls")
    size = st.slider("Chunk size (words)", 30, 300, 120, 10)
    overlap = st.slider("Chunk overlap (words)", 0, 80, 30, 5)
    k = st.slider("Passages retrieved (k)", 1, 8, 4)
    threshold = st.slider("Minimum similarity", 0.0, 1.0, 0.10, 0.01)
    strict = st.toggle("Answer strictly from documents", value=True)
    response_length = st.radio("Response length", ["Short", "Detailed"], horizontal=True)
    st.divider()
    st.subheader("Knowledge base")
    use_sample = st.checkbox("Include sample documents", value=True)
    uploaded_files = st.file_uploader(
        "Upload .txt / .md / .pdf", type=["txt", "md", "pdf"], accept_multiple_files=True
    )

mode_class = "claude" if api_key else "offline"
mode_label = "CLAUDE ENABLED" if api_key else "OFFLINE READY"
st.markdown(
    f"""
    <section class="dm-hero">
      <div>
        <div class="dm-eyebrow">MCA · Generative AI Capstone</div>
        <h1 class="dm-title">DocuMind</h1>
        <p class="dm-description">
          An evidence-first document assistant that retrieves relevant passages
          and answers with citations.
        </p>
        <div class="dm-workflow">
          <span class="dm-step">Documents</span><span class="dm-arrow">›</span>
          <span class="dm-step">Chunking</span><span class="dm-arrow">›</span>
          <span class="dm-step">Retrieval</span><span class="dm-arrow">›</span>
          <span class="dm-step">Grounded answer</span>
        </div>
      </div>
      <div class="dm-status">
        <span class="dm-status-label dm-status-{mode_class}">{mode_label}</span>
        <p class="dm-status-note">AI-generated output · verify against sources</p>
      </div>
    </section>
    """,
    unsafe_allow_html=True,
)
if api_key:
    st.warning(
        "Claude mode is active. Retrieved document passages will be sent to Anthropic "
        "to generate answers."
    )

if overlap >= size:
    st.sidebar.error("Overlap must be smaller than chunk size.")
    st.stop()

if "uploaded_docs" not in st.session_state:
    st.session_state.uploaded_docs = {}
if "removed_docs" not in st.session_state:
    st.session_state.removed_docs = set()

for uploaded in uploaded_files or []:
    raw = uploaded.getvalue()
    digest = hashlib.sha256(raw).hexdigest()
    previous = st.session_state.uploaded_docs.get(uploaded.name)
    if previous is None or previous[0] != digest:
        st.session_state.uploaded_docs[uploaded.name] = (digest, raw)
        st.session_state.removed_docs.discard(uploaded.name)

docs: dict[str, str] = {}
load_errors: dict[str, str] = {}
if use_sample:
    for sample_path in sorted(SAMPLE.glob("*.txt")):
        if sample_path.name in st.session_state.removed_docs:
            continue
        try:
            docs[sample_path.name] = load_text(sample_path.name, sample_path.read_bytes())
        except ValueError as exc:
            load_errors[sample_path.name] = str(exc)
for name, (_, raw) in st.session_state.uploaded_docs.items():
    if name in st.session_state.removed_docs:
        continue
    try:
        docs[name] = load_text(name, raw)
    except ValueError as exc:
        load_errors[name] = str(exc)

available_retrievers = ["TF-IDF"]
if importlib.util.find_spec("sentence_transformers") is not None:
    available_retrievers.append("Sentence embeddings")
with st.sidebar:
    retriever_choice = st.selectbox("Retriever", available_retrievers)
    st.subheader("Document manager")
    if not docs:
        st.caption("No readable documents are indexed.")
    else:
        for doc_name, text in docs.items():
            doc_chunks = chunk_text(doc_name, text, size, overlap)
            stats = document_stats(text, doc_chunks)
            col_name, col_remove = st.columns([4, 1])
            col_name.markdown(
                f"**{doc_name}**  \n{stats['word_count']} words · "
                f"{stats['chunk_count']} chunks"
            )
            if col_remove.button("×", key=f"remove-{doc_name}", help=f"Remove {doc_name}"):
                st.session_state.removed_docs.add(doc_name)
                st.session_state.uploaded_docs.pop(doc_name, None)
                st.rerun()
    for doc_name in load_errors:
        col_error, col_remove = st.columns([4, 1])
        col_error.markdown(f"**{doc_name}**  \nNot indexed · unreadable")
        if col_remove.button("×", key=f"remove-error-{doc_name}", help=f"Remove {doc_name}"):
            st.session_state.removed_docs.add(doc_name)
            st.session_state.uploaded_docs.pop(doc_name, None)
            st.rerun()
    if st.button("Re-index"):
        st.cache_resource.clear()
        st.rerun()
    for error in load_errors.values():
        st.warning(error)

if not docs:
    st.info("Upload a document or enable the sample documents to begin.")
    st.stop()


@st.cache_resource(show_spinner="Indexing documents...")
def build_index(
    items: tuple[tuple[str, str], ...], chunk_size: int, chunk_overlap: int, method: str
) -> Retriever | SentenceEmbeddingRetriever:
    """Build and cache an index for document contents and retrieval settings."""
    return create_index(items, chunk_size, chunk_overlap, method)


try:
    retriever = build_index(tuple(sorted(docs.items())), size, overlap, retriever_choice)
except (RuntimeError, ValueError) as exc:
    st.error(str(exc))
    st.stop()

doc_names = sorted(docs)
tab_chat, tab_eval, tab_about = st.tabs(["💬 Chat", "📊 Evaluation", "ℹ️ About"])

with tab_chat:
    st.subheader("Ask your documents")
    metric_docs, metric_chunks, metric_retriever = st.columns(3)
    metric_docs.metric("Indexed documents", len(docs))
    metric_chunks.metric("Passage chunks", len(retriever.chunks))
    metric_retriever.metric("Retriever", retriever_choice)
    st.caption("Ask a question in natural language. Each answer includes the passages used.")
    selected_docs = st.multiselect(
        "Search only in:", doc_names, default=[], help="Leave empty to search every document."
    )
    allowed_docs = set(selected_docs) if selected_docs else None
    st.session_state.setdefault("history", [])
    col_new, col_export = st.columns(2)
    if col_new.button("New chat"):
        st.session_state.history = []
        st.rerun()
    col_export.download_button(
        "Export chat",
        data=export_chat(st.session_state.history),
        file_name="documind-chat.md",
        mime="text/markdown",
        use_container_width=True,
    )

    for turn in st.session_state.history:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
            sources = turn.get("sources", [])
            if turn["role"] == "assistant" and sources:
                with st.expander("Sources"):
                    for index, source in enumerate(sources, 1):
                        st.markdown(
                            f"**[{index}] {source['doc']} · chunk {source['chunk']}** "
                            f"(similarity {source['score']:.2f})"
                        )
                        st.markdown(source["text"])

    question = st.chat_input("Ask a question about your documents")
    if question:
        context_query = rewrite_followup(question, st.session_state.history)
        st.session_state.history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        hits = retriever.search(
            context_query, k=k, min_score=threshold, allowed_docs=allowed_docs
        )
        answer = NOT_FOUND
        answer_mode = "offline"
        sources = []
        with st.chat_message("assistant"):
            if not hits:
                st.markdown(answer)
                st.caption("No passages met the similarity threshold.")
            else:
                top_score = hits[0].score
                confidence = "High" if top_score >= 0.5 else "Medium" if top_score >= 0.2 else "Low"
                st.caption(f"Retrieval confidence: {confidence} ({top_score:.2f} similarity)")
                with st.spinner("Thinking..."):
                    chunks, status = stream_answer(
                        context_query,
                        hits,
                        api_key or None,
                        model,
                        strict=strict,
                        detailed=response_length == "Detailed",
                    )
                    try:
                        answer = st.write_stream(chunks)
                        answer_mode = status["mode"]
                        if "error" in status:
                            st.warning(status["error"])
                    except Exception:
                        st.warning("Claude streaming failed; showing an offline extractive answer.")
                        answer = extractive_answer(
                            context_query, hits, n=3 if response_length == "Detailed" else 1
                        )
                        answer_mode = "offline"
                st.caption(f"Response mode: {answer_mode}")
                with st.expander("Sources"):
                    for index, hit in enumerate(hits, 1):
                        st.markdown(
                            f"**[{index}] {hit.chunk.doc} · chunk {hit.chunk.index + 1}** "
                            f"(similarity {hit.score:.2f})"
                        )
                        st.markdown(
                            highlight_terms(hit.chunk.text, question),
                            unsafe_allow_html=True,
                        )
                        sources.append({
                            "doc": hit.chunk.doc,
                            "chunk": hit.chunk.index + 1,
                            "score": hit.score,
                            "text": hit.chunk.text,
                        })
        st.session_state.history.append({
            "role": "assistant", "content": answer, "sources": sources,
        })

with tab_eval:
    st.subheader("Retrieval evaluation")
    st.caption(
        "Measure document retrieval against labeled questions, compare a keyword baseline, "
        "and inspect performance across chunk sizes."
    )
    custom_file = st.file_uploader(
        "Upload evaluation cases (JSON)", type=["json"], key="eval-cases"
    )
    cases: list[dict[str, str]] = []
    if custom_file is not None:
        try:
            cases = validate_eval_cases(custom_file.getvalue())
            st.success(f"Validated {len(cases)} evaluation case(s).")
        except ValueError as exc:
            st.error(str(exc))
    else:
        try:
            cases = validate_eval_cases((SAMPLE / "eval_cases.json").read_bytes())
        except ValueError as exc:
            st.error(f"The bundled evaluation file is invalid: {exc}")

    if st.button("Run evaluation"):
        matching_cases = [case for case in cases if case["doc"] in docs]
        if not matching_cases:
            st.warning("No evaluation cases refer to indexed documents.")
        else:
            at_one = evaluate(retriever, matching_cases, k=1)
            at_three = evaluate(retriever, matching_cases, k=3)
            baseline = evaluate_keyword_baseline(docs, matching_cases, k=3)
            result = evaluate(retriever, matching_cases, k=min(k, 3))
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Cases", result["cases"])
            c2.metric("Hit@1", f"{at_one['hit@1']:.0%}")
            c3.metric("Hit@3", f"{at_three['hit@3']:.0%}")
            c4.metric("MRR", f"{at_three['mrr']:.2f}")
            st.caption(
                f"Keyword baseline hit@3: {baseline['hit@3']:.0%} · "
                f"MRR: {baseline['mrr']:.2f}"
            )
            table = []
            for case in matching_cases:
                hits = retriever.search(case["question"], k=3)
                rank = next((
                    index for index, hit in enumerate(hits, 1)
                    if hit.chunk.doc == case["doc"]
                    and case["keyword"].lower() in hit.chunk.text.lower()
                ), None)
                table.append({
                    "Question": case["question"],
                    "Expected document": case["doc"],
                    "Rank": rank or "Miss",
                })
            st.dataframe(table, use_container_width=True, hide_index=True)
            csv_buffer = io.StringIO()
            writer = csv.DictWriter(csv_buffer, fieldnames=table[0].keys())
            writer.writeheader()
            writer.writerows(table)
            st.download_button(
                "Download evaluation CSV",
                data=csv_buffer.getvalue(),
                file_name="documind-evaluation.csv",
                mime="text/csv",
            )
            size_results = evaluate_chunk_sizes(docs, matching_cases)
            st.subheader("Chunk-size comparison")
            st.line_chart(size_results, x="chunk_size", y=["hit@3", "mrr"])

with tab_about:
    st.subheader("Project overview")
    st.caption(
        "DocuMind demonstrates a Retrieval-Augmented Generation workflow for question "
        "answering over private documents."
    )
    overview_columns = st.columns(3)
    overview = [
        ("01 · Ingest", "Load TXT, Markdown, and text-enabled PDF files, then split them "
         "into overlapping word chunks."),
        ("02 · Retrieve", "Rank relevant passages with local TF-IDF by default, or use "
         "the optional sentence-embedding retriever."),
        ("03 · Generate", "Answer with numbered citations using Claude or a local "
         "extractive fallback when no API key is configured."),
    ]
    for column, (heading, description) in zip(overview_columns, overview):
        with column:
            with st.container(border=True):
                st.markdown(f"**{heading}**")
                st.write(description)
    st.markdown("#### Responsible use")
    st.info(
        "Generated answers can be incomplete or incorrect. Validate every claim against "
        "the cited passage. In Claude mode, retrieved passages are sent to Anthropic; "
        "offline mode keeps answer generation on this device."
    )
