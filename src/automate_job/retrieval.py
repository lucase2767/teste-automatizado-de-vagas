"""Retrievers over an in-memory chunk index: BM25, dense and hybrid (reciprocal rank fusion).

A CV is a few dozen chunks, so a NumPy matrix is the right tool. The `Retriever` protocol is the
seam where a vector database (pgvector, Qdrant) plugs in when the corpus becomes many CVs.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .embeddings import Embedder, HashingEmbedder
from .schemas import Chunk
from .text import tokenize


@dataclass(frozen=True)
class Scored:
    chunk: Chunk
    score: float


class Retriever(Protocol):
    def index(self, chunks: list[Chunk]) -> None: ...

    def search(self, query: str, k: int) -> list[Scored]: ...


class BM25Retriever:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self._chunks: list[Chunk] = []
        self._tf: list[Counter[str]] = []
        self._idf: dict[str, float] = {}
        self._lengths: list[int] = []
        self._avg_len = 0.0

    def index(self, chunks: list[Chunk]) -> None:
        self._chunks = chunks
        docs = [tokenize(c.index_text) for c in chunks]
        self._tf = [Counter(d) for d in docs]
        self._lengths = [len(d) for d in docs]
        self._avg_len = (sum(self._lengths) / len(docs)) if docs else 0.0
        df = Counter(term for d in docs for term in set(d))
        n = len(docs)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int) -> list[Scored]:
        terms = tokenize(query)
        scored: list[Scored] = []
        for chunk, tf, length in zip(self._chunks, self._tf, self._lengths, strict=True):
            score = 0.0
            for term in terms:
                f = tf.get(term, 0)
                if f:
                    norm = f + self.k1 * (1 - self.b + self.b * length / (self._avg_len or 1.0))
                    score += self._idf[term] * f * (self.k1 + 1) / norm
            scored.append(Scored(chunk, score))
        scored.sort(key=lambda s: s.score, reverse=True)
        return scored[:k]


class DenseRetriever:
    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder
        self._chunks: list[Chunk] = []
        self._matrix = np.zeros((0, 0), dtype=np.float32)

    def index(self, chunks: list[Chunk]) -> None:
        self._chunks = chunks
        if chunks:
            self._matrix = self.embedder.embed([c.index_text for c in chunks])

    def search(self, query: str, k: int) -> list[Scored]:
        if not self._chunks:
            return []
        scores = self._matrix @ self.embedder.embed([query])[0]
        order = np.argsort(-scores, kind="stable")[:k]
        return [Scored(self._chunks[i], float(scores[i])) for i in order]


class HybridRetriever:
    """Fuses rankings with reciprocal rank fusion, which needs no score calibration."""

    def __init__(self, retrievers: list[Retriever], rrf_k: int = 60) -> None:
        self.retrievers = retrievers
        self.rrf_k = rrf_k
        self._size = 0

    def index(self, chunks: list[Chunk]) -> None:
        self._size = len(chunks)
        for retriever in self.retrievers:
            retriever.index(chunks)

    def search(self, query: str, k: int) -> list[Scored]:
        fused: dict[str, float] = {}
        by_id: dict[str, Chunk] = {}
        for retriever in self.retrievers:
            for rank, hit in enumerate(retriever.search(query, self._size), start=1):
                fused[hit.chunk.id] = fused.get(hit.chunk.id, 0.0) + 1.0 / (self.rrf_k + rank)
                by_id[hit.chunk.id] = hit.chunk
        ranked = sorted(fused.items(), key=lambda item: item[1], reverse=True)[:k]
        return [Scored(by_id[chunk_id], score) for chunk_id, score in ranked]


RETRIEVERS = ("bm25", "dense", "hybrid")


def build_retriever(name: str, embedder: Embedder | None = None) -> Retriever:
    embedder = embedder or HashingEmbedder()
    if name == "bm25":
        return BM25Retriever()
    if name == "dense":
        return DenseRetriever(embedder)
    if name == "hybrid":
        return HybridRetriever([BM25Retriever(), DenseRetriever(embedder)])
    raise ValueError(f"Unknown retriever {name!r}. Options: {list(RETRIEVERS)}")
