"""Reciprocal Rank Fusion (RRF).

RRF fuses ranked lists using only ranks — no score normalization needed,
which matters because BM25 scores and cosine similarities live on
incomparable scales.

    score(d) = Σ_lists  1 / (k + rank_d)

k=60 is the standard constant from Cormack et al. (2009); it dampens the
dominance of rank-1 items so a document that is #3 in *both* lists can
beat one that is #1 in only one.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class FusedHit:
    chunk_id: str
    score: float
    ranks: dict[str, int] = field(default_factory=dict)  # list name → 1-based rank


def rrf_fuse(
    ranked_lists: dict[str, list[tuple[str, float]]],
    k: int = 60,
    top_k: int | None = None,
) -> list[FusedHit]:
    """ranked_lists: {"lexical": [(chunk_id, score), ...], "vector": [...]}"""
    fused: dict[str, FusedHit] = {}
    for list_name, hits in ranked_lists.items():
        for rank, (chunk_id, _score) in enumerate(hits, start=1):
            hit = fused.get(chunk_id)
            if hit is None:
                hit = fused[chunk_id] = FusedHit(chunk_id=chunk_id, score=0.0)
            hit.score += 1.0 / (k + rank)
            hit.ranks[list_name] = rank

    out = sorted(fused.values(), key=lambda h: (-h.score, h.chunk_id))
    return out[:top_k] if top_k else out
