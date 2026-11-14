"""Embedders. All return L2-normalised vectors, so a dot product is the cosine similarity."""

from __future__ import annotations

import zlib
from typing import Protocol

import httpx
import numpy as np

from .text import tokenize


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class HashingEmbedder:
    """Dependency-free lexical baseline: hashed word and character n-gram counts.

    It has no notion of meaning. It exists so the project runs offline and in CI, and so the
    evaluation has an honest floor to compare real embedding models against.
    """

    name = "hashing"

    def __init__(self, dim: int = 4096, ngram_range: tuple[int, int] = (3, 5)) -> None:
        self.dim = dim
        self.ngram_range = ngram_range

    def _features(self, text: str) -> list[tuple[str, float]]:
        features: list[tuple[str, float]] = []
        lo, hi = self.ngram_range
        for token in tokenize(text):
            features.append((f"w:{token}", 1.0))
            padded = f"<{token}>"
            for n in range(lo, hi + 1):
                for i in range(len(padded) - n + 1):
                    features.append((f"c:{padded[i : i + n]}", 0.3))
        return features

    def embed(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feature, weight in self._features(text):
                h = zlib.crc32(feature.encode("utf-8"))  # stable across processes, unlike hash()
                sign = 1.0 if (h >> 31) & 1 else -1.0
                matrix[row, h % self.dim] += sign * weight
        return _normalize_rows(matrix)


class ApiEmbedder:
    """Embeddings from any OpenAI-compatible `/embeddings` endpoint (Ollama included)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        batch_size: int = 64,
        timeout: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.name = model
        self.model = model
        self.batch_size = batch_size
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"), headers=headers, timeout=timeout, transport=transport
        )

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            response = self._http.post("/embeddings", json={"model": self.model, "input": batch})
            response.raise_for_status()
            data = sorted(response.json()["data"], key=lambda item: item["index"])
            vectors.extend(item["embedding"] for item in data)
        return _normalize_rows(np.asarray(vectors, dtype=np.float32))
