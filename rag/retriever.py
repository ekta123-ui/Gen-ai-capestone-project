"""TF-IDF retriever with cosine similarity (no external services needed)."""
from __future__ import annotations
from dataclasses import dataclass
import importlib
from typing import Protocol
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from .chunker import Chunk


@dataclass
class Hit:
    chunk: Chunk
    score: float


class SearchableRetriever(Protocol):
    chunks: list[Chunk]

    def search(self, query: str, k: int = 4, min_score: float = 0.0,
               allowed_docs: set[str] | None = None) -> list[Hit]:
        """Return ranked chunks matching the supplied retrieval constraints."""


class EmbeddingModel(Protocol):
    def encode(self, texts: list[str], normalize_embeddings: bool = True) -> np.ndarray:
        """Encode texts as normalized vectors."""


class Retriever:
    def __init__(self, chunks: list[Chunk]):
        if not chunks:
            raise ValueError("No chunks to index")
        self.chunks = chunks
        self.vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vec.fit_transform([c.text for c in chunks])

    def search(self, query: str, k: int = 4, min_score: float = 0.0,
               allowed_docs: set[str] | None = None) -> list[Hit]:
        q = self.vec.transform([query])
        sims = cosine_similarity(q, self.matrix).ravel()
        order = np.argsort(-sims)
        return [
            Hit(self.chunks[i], float(sims[i])) for i in order
            if sims[i] > 0
            and sims[i] >= min_score
            and (allowed_docs is None or self.chunks[i].doc in allowed_docs)
        ][:k]


class SentenceEmbeddingRetriever:
    """Local sentence-transformer retriever; the model must already be cached."""

    def __init__(self, chunks: list[Chunk], model: EmbeddingModel | None = None):
        if not chunks:
            raise ValueError("No chunks to index")
        if model is None:
            try:
                sentence_transformers = importlib.import_module("sentence_transformers")
                model = sentence_transformers.SentenceTransformer(
                    "all-MiniLM-L6-v2", local_files_only=True
                )
            except Exception as exc:
                raise RuntimeError(
                    "Sentence embeddings are unavailable offline. Install "
                    "sentence-transformers and cache all-MiniLM-L6-v2 first."
                ) from exc
        self.chunks = chunks
        self.model = model
        self.matrix = np.asarray(
            model.encode([chunk.text for chunk in chunks], normalize_embeddings=True)
        )

    def search(self, query: str, k: int = 4, min_score: float = 0.0,
               allowed_docs: set[str] | None = None) -> list[Hit]:
        """Return the highest-scoring chunks matching filters and threshold."""
        query_vector = np.asarray(
            self.model.encode([query], normalize_embeddings=True)
        )[0]
        scores = self.matrix @ query_vector
        order = np.argsort(-scores)
        return [
            Hit(self.chunks[index], float(scores[index])) for index in order
            if scores[index] > 0
            and scores[index] >= min_score
            and (allowed_docs is None or self.chunks[index].doc in allowed_docs)
        ][:k]
