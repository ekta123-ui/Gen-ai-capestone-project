"""Retrieval evaluation: hit@k and MRR over (question, expected_doc, expected_keyword) cases."""
from __future__ import annotations
from .retriever import Retriever


def evaluate(retriever: Retriever, cases: list[dict], k: int = 3) -> dict:
    hits_at_k, rr = 0, 0.0
    for c in cases:
        res = retriever.search(c["question"], k=k)
        rank = next((i + 1 for i, h in enumerate(res)
                     if h.chunk.doc == c["doc"] and c["keyword"].lower() in h.chunk.text.lower()), None)
        if rank:
            hits_at_k += 1
            rr += 1 / rank
    n = max(len(cases), 1)
    return {"cases": len(cases), f"hit@{k}": hits_at_k / n, "mrr": rr / n}
