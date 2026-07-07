"""Second-stage reranking.

The fusion stage optimizes recall (cast a wide net); the cross-encoder
optimizes precision at the top. It reads query and passage *together*
(full attention), which is far more accurate than bi-encoder cosine —
and far more expensive, which is why it only sees the top-N candidates.
"""

from __future__ import annotations

from typing import Protocol

import structlog

logger = structlog.get_logger(__name__)


class Reranker(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        from sentence_transformers import CrossEncoder  # lazy heavy import

        self._model = CrossEncoder(model_name, max_length=512)
        logger.info("reranker_loaded", model=model_name)

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        scores = self._model.predict([(query, p) for p in passages], show_progress_bar=False)
        return [float(s) for s in scores]


class NoOpReranker:
    """Preserves incoming order (descending pseudo-scores). Test/offline path."""

    def score(self, query: str, passages: list[str]) -> list[float]:
        n = len(passages)
        return [float(n - i) for i in range(n)]


def build_reranker(backend: str, model_name: str) -> Reranker:
    if backend == "cross-encoder":
        return CrossEncoderReranker(model_name)
    if backend == "none":
        return NoOpReranker()
    raise ValueError(f"Unknown reranker backend: {backend}")
