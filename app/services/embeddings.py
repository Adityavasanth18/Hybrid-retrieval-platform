"""Embedding providers behind a single protocol.

* SentenceTransformerEmbedder — real semantic embeddings (production).
* HashingEmbedder — deterministic char-n-gram hashing projection.
  No model download, no torch. Used in tests/CI so the entire pipeline
  runs offline. It captures lexical-ish similarity only — never use it
  for quality benchmarks.
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


class EmbeddingProvider(Protocol):
    dim: int

    def encode(self, texts: list[str]) -> np.ndarray:  # (n, dim) float32, L2-normalized
        ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer  # heavy import, lazy

        self._model = SentenceTransformer(model_name)
        self.dim = int(self._model.get_sentence_embedding_dimension())
        logger.info("embedder_loaded", backend="sentence-transformers", model=model_name, dim=self.dim)

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(
            texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
        )
        return vecs.astype(np.float32)


class HashingEmbedder:
    """Deterministic bag-of-n-grams hashed into a dense vector."""

    _token_re = re.compile(r"[a-z0-9]+")

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        logger.info("embedder_loaded", backend="hashing", dim=dim)

    def _features(self, text: str) -> list[str]:
        tokens = self._token_re.findall(text.lower())
        feats = list(tokens)
        feats += [" ".join(pair) for pair in zip(tokens, tokens[1:])]  # bigrams
        return feats

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for feat in self._features(text):
                digest = hashlib.md5(feat.encode()).digest()
                idx = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                out[i, idx] += sign
            norm = np.linalg.norm(out[i])
            if norm > 0:
                out[i] /= norm
        return out


def build_embedder(backend: str, model_name: str, dim: int) -> EmbeddingProvider:
    if backend == "sentence-transformers":
        return SentenceTransformerEmbedder(model_name)
    if backend == "hashing":
        return HashingEmbedder(dim)
    raise ValueError(f"Unknown embedding backend: {backend}")
