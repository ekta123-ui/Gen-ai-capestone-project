"""Retrieval evaluation: hit@k and MRR over (question, expected_doc, expected_keyword) cases."""
from __future__ import annotations
import json
from typing import Sequence
from .chunker import chunk_text
from .retriever import Retriever, SearchableRetriever


def evaluate(retriever: SearchableRetriever, cases: list[dict], k: int = 3) -> dict:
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


def validate_eval_cases(contents: str | bytes) -> list[dict[str, str]]:
    """Parse and validate JSON evaluation cases with actionable errors."""
    try:
        parsed = json.loads(contents)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"Invalid JSON: {exc}") from exc
    if not isinstance(parsed, list) or not parsed:
        raise ValueError("The evaluation file must contain a non-empty JSON array.")
    validated: list[dict[str, str]] = []
    for index, case in enumerate(parsed, 1):
        if not isinstance(case, dict):
            raise ValueError(f"Case {index} must be a JSON object.")
        missing = [field for field in ("question", "doc", "keyword") if field not in case]
        if missing:
            raise ValueError(f"Case {index} is missing: {', '.join(missing)}.")
        for field in ("question", "doc", "keyword"):
            if not isinstance(case[field], str) or not case[field].strip():
                raise ValueError(f"Case {index} field '{field}' must be a non-empty string.")
        validated.append({field: case[field].strip()
                          for field in ("question", "doc", "keyword")})
    return validated


def evaluate_chunk_sizes(
    documents: dict[str, str],
    cases: Sequence[dict[str, str]],
    sizes: Sequence[int] = (30, 50, 80, 120, 200),
    k: int = 3,
) -> list[dict[str, float | int]]:
    """Measure hit@3 and MRR across chunk sizes using the supplied documents."""
    results: list[dict[str, float | int]] = []
    for size in sizes:
        overlap = min(30, size // 4)
        chunks = [
            chunk for name, text in documents.items()
            for chunk in chunk_text(name, text, size=size, overlap=overlap)
        ]
        if not chunks:
            continue
        metrics = evaluate(Retriever(chunks), list(cases), k=k)
        results.append({
            "chunk_size": size,
            "hit@3": float(metrics[f"hit@{k}"]),
            "mrr": float(metrics["mrr"]),
        })
    return results


def evaluate_keyword_baseline(
    documents: dict[str, str], cases: Sequence[dict[str, str]], k: int = 3
) -> dict[str, float | int]:
    """Score a simple per-case keyword-frequency document ranking baseline."""
    hits = 0
    reciprocal_rank = 0.0
    for case in cases:
        keyword = case["keyword"].casefold()
        ranked_docs = sorted(
            documents,
            key=lambda name: documents[name].casefold().count(keyword),
            reverse=True,
        )
        rank = next((index for index, name in enumerate(ranked_docs, 1)
                     if name == case["doc"]), None)
        if rank is not None and rank <= k:
            hits += 1
            reciprocal_rank += 1 / rank
    count = max(len(cases), 1)
    return {"cases": len(cases), f"hit@{k}": hits / count,
            "mrr": reciprocal_rank / count}
