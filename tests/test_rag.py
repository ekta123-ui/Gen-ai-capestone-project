import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pytest
from rag.chunker import chunk_text
from rag.retriever import Retriever
from rag.llm import extractive_answer, generate
from rag.evaluate import evaluate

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
