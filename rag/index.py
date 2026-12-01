"""Document index construction."""
from __future__ import annotations

from .chunker import chunk_text
from .retriever import Retriever, SentenceEmbeddingRetriever


def create_index(
    items: tuple[tuple[str, str], ...], size: int, overlap: int, method: str = "TF-IDF"
) -> Retriever | SentenceEmbeddingRetriever:
    """Create a retriever for named document texts and the requested settings."""
    chunks = [
        chunk for name, text in items
        for chunk in chunk_text(name, text, size, overlap)
    ]
    if not chunks:
        raise ValueError("The documents contained no readable text.")
    if method == "Sentence embeddings":
        return SentenceEmbeddingRetriever(chunks)
    if method != "TF-IDF":
        raise ValueError(f"Unknown retriever: {method}")
    return Retriever(chunks)
