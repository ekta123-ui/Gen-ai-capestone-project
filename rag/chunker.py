"""Split documents into overlapping word windows so retrieval stays focused."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence


@dataclass
class Chunk:
    doc: str
    index: int
    text: str


def chunk_text(doc: str, text: str, size: int = 120, overlap: int = 30) -> list[Chunk]:
    if size <= overlap:
        raise ValueError("size must be larger than overlap")
    words = text.split()
    chunks, step, i = [], size - overlap, 0
    while i < len(words):
        piece = " ".join(words[i:i + size])
        if piece.strip():
            chunks.append(Chunk(doc, len(chunks), piece))
        if i + size >= len(words):
            break
        i += step
    return chunks


def document_stats(text: str, chunks: Sequence[Chunk]) -> dict[str, int]:
    """Return word and chunk counts for one document."""
    return {"word_count": len(text.split()), "chunk_count": len(chunks)}
