import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pytest
import numpy as np
from rag.chat import export_chat, highlight_terms, rewrite_followup
from rag.chunker import chunk_text, document_stats
from rag.evaluate import (
    evaluate,
    evaluate_chunk_sizes,
    evaluate_keyword_baseline,
    validate_eval_cases,
)
from rag.index import create_index
from rag.llm import build_prompt, extractive_answer, generate, stream_answer
from rag.loader import load_text
from rag.retriever import Retriever, SentenceEmbeddingRetriever

DOCS = pathlib.Path(__file__).resolve().parents[1] / "sample_docs"


def build():
    chunks = []
    for p in sorted(DOCS.glob("*.txt")):
        chunks += chunk_text(p.name, p.read_text())
    return Retriever(chunks)


def test_chunk_overlap_and_coverage():
    text = " ".join(f"w{i}" for i in range(300))
    ch = chunk_text("d", text, size=100, overlap=20)
    assert len(ch) >= 3
    assert ch[0].text.split()[-20:] == ch[1].text.split()[:20]
    assert "w299" in ch[-1].text


def test_chunk_bad_params():
    with pytest.raises(ValueError):
        chunk_text("d", "a b c", size=10, overlap=10)


def test_retrieval_finds_right_doc():
    r = build()
    top = r.search("What is the Paris Agreement temperature goal?", k=1)[0]
    assert top.chunk.doc == "climate_basics.txt"


def test_offline_answer_has_citation():
    r = build()
    q = "How does RAG reduce hallucination?"
    ans = extractive_answer(q, r.search(q, k=3))
    assert "[" in ans and "retriev" in ans.lower()


def test_no_hits_graceful(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    ans, mode = generate("anything", [])
    assert "could not find" in ans and mode == "offline"


def test_eval_quality():
    r = build()
    cases = json.loads((DOCS / "eval_cases.json").read_text())
    m = evaluate(r, cases, k=3)
    assert m["hit@3"] >= 0.8


def test_document_stats():
    text = "one two three four five"
    chunks = chunk_text("doc.txt", text, size=3, overlap=1)
    assert document_stats(text, chunks) == {"word_count": 5, "chunk_count": 2}


def test_retrieval_threshold_and_document_filter():
    r = Retriever([
        *chunk_text("alpha.txt", "blue planet climate", 10, 0),
        *chunk_text("beta.txt", "blue machine learning", 10, 0),
    ])
    assert r.search("blue", k=2, allowed_docs={"alpha.txt"})[0].chunk.doc == "alpha.txt"
    assert r.search("blue", k=2, min_score=1.0) == []


def test_rewrite_followup_includes_previous_user_context():
    history = [
        {"role": "user", "content": "What is the Paris Agreement temperature goal?"},
        {"role": "assistant", "content": "It aims to limit warming."},
    ]
    rewritten = rewrite_followup("How is it measured?", history)
    assert "Paris Agreement temperature goal" in rewritten
    assert "limit warming" in rewritten
    assert "How is it measured?" in rewritten
    assert rewrite_followup("First question?", []) == "First question?"


def test_export_chat_includes_cited_source_metadata():
    markdown = export_chat([
        {"role": "user", "content": "Question"},
        {"role": "assistant", "content": "Answer [1]", "sources": [
            {"doc": "guide.md", "chunk": 2},
        ]},
    ])
    assert "Answer [1]" in markdown
    assert "[1] guide.md (chunk 2)" in markdown


def test_highlight_terms_escapes_html_and_marks_question_words():
    highlighted = highlight_terms("<b>Climate</b> changes", "climate")
    assert "<mark>Climate</mark>" in highlighted
    assert "&lt;b&gt;" in highlighted
    assert "<b>" not in highlighted


def test_validate_eval_cases_reports_invalid_fields():
    valid = validate_eval_cases(
        '[{"question":"Q","doc":"guide.md","keyword":"term"}]'
    )
    assert valid == [{"question": "Q", "doc": "guide.md", "keyword": "term"}]
    with pytest.raises(ValueError, match="Case 1 is missing: keyword"):
        validate_eval_cases('[{"question":"Q","doc":"guide.md"}]')
    with pytest.raises(ValueError, match="Invalid JSON"):
        validate_eval_cases("{")


def test_evaluate_chunk_sizes_and_keyword_baseline():
    docs = {"guide.txt": "solar panels photovoltaic electricity. " * 20}
    cases = [{"question": "How do solar panels work?", "doc": "guide.txt",
              "keyword": "photovoltaic"}]
    sizes = evaluate_chunk_sizes(docs, cases, sizes=(30, 50))
    assert [row["chunk_size"] for row in sizes] == [30, 50]
    assert all("hit@3" in row and "mrr" in row for row in sizes)
    assert evaluate_keyword_baseline(docs, cases)["hit@3"] == 1


def test_stream_answer_uses_offline_mode_without_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    hits = build().search("What is the Paris Agreement temperature goal?", k=1)
    stream, status = stream_answer("What is the Paris Agreement temperature goal?", hits)
    assert status["mode"] == "offline"
    assert "Paris Agreement" in "".join(stream)


def test_prompt_applies_grounding_and_length_controls():
    hits = build().search("What is the Paris Agreement temperature goal?", k=1)
    prompt = build_prompt("Question", hits, strict=False, detailed=True)
    assert "clearly separate any background knowledge" in prompt
    assert "Give a detailed answer" in prompt


def test_local_embedding_retriever_accepts_injected_model():
    class FakeModel:
        def encode(self, texts, normalize_embeddings=True):
            del normalize_embeddings
            return np.array([
                [1.0, 0.0] if "climate" in text.lower() else [0.0, 1.0]
                for text in texts
            ])

    chunks = [
        *chunk_text("climate.txt", "climate facts", 10, 0),
        *chunk_text("other.txt", "other facts", 10, 0),
    ]
    retriever = SentenceEmbeddingRetriever(chunks, model=FakeModel())
    assert retriever.search("climate question", k=1)[0].chunk.doc == "climate.txt"


def test_create_index_builds_requested_tfidf_index():
    index = create_index((("doc.txt", "some useful text"),), 10, 0)
    assert isinstance(index, Retriever)
    assert index.search("useful", k=1)[0].chunk.doc == "doc.txt"


def test_load_text_reports_empty_documents():
    with pytest.raises(ValueError, match="empty or contains no readable text"):
        load_text("empty.txt", b"   ")
