"""Retrieval pipeline: cache → (BM25 ∥ vector) → RRF → rerank → hydrate.

Modes:
  bm25    — lexical only
  vector  — semantic only
  hybrid  — both arms fused with RRF (default)

Reranking (optional) rescoreds the top `rerank_candidates` fused hits
with a cross-encoder before final truncation to top_k.
"""

from __future__ import annotations

import time

import structlog
from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app.db.models import Chunk
from app.schemas.api import SearchHit, SearchResponse
from app.services.cache import SearchCache
from app.services.embeddings import EmbeddingProvider
from app.services.fusion import rrf_fuse
from app.services.lexical import LexicalIndex
from app.services.reranker import Reranker
from app.services.vector_index import VectorIndex

logger = structlog.get_logger(__name__)


class RetrievalService:
    def __init__(
        self,
        lexical: LexicalIndex,
        vectors: VectorIndex,
        embedder: EmbeddingProvider,
        reranker: Reranker,
        cache: SearchCache,
        candidates_per_arm: int = 50,
        rrf_k: int = 60,
        rerank_candidates: int = 40,
    ) -> None:
        self.lexical = lexical
        self.vectors = vectors
        self.embedder = embedder
        self.reranker = reranker
        self.cache = cache
        self.candidates_per_arm = candidates_per_arm
        self.rrf_k = rrf_k
        self.rerank_candidates = rerank_candidates

    # ── public API ───────────────────────────────────────────────

    def search(
        self,
        session: Session,
        query: str,
        mode: str = "hybrid",
        top_k: int = 10,
        rerank: bool = False,
    ) -> SearchResponse:
        started = time.perf_counter()
        cache_key = self.cache.key(query, mode, top_k, rerank)

        cached = self.cache.get(cache_key)
        if cached is not None:
            took = (time.perf_counter() - started) * 1000
            logger.info("search_cache_hit", query=query, took_ms=round(took, 2))
            return SearchResponse(
                query=query, mode=mode, reranked=rerank, cached=True,
                took_ms=round(took, 2),
                hits=[SearchHit(**h) for h in cached],
            )

        hits = self._retrieve(session, query, mode, top_k, rerank)
        took = (time.perf_counter() - started) * 1000

        self.cache.set(cache_key, [h.model_dump() for h in hits])
        logger.info(
            "search_completed", query=query, mode=mode, rerank=rerank,
            hits=len(hits), took_ms=round(took, 2),
        )
        return SearchResponse(
            query=query, mode=mode, reranked=rerank, cached=False,
            took_ms=round(took, 2), hits=hits,
        )

    # ── internals ────────────────────────────────────────────────

    def _retrieve(
        self, session: Session, query: str, mode: str, top_k: int, rerank: bool
    ) -> list[SearchHit]:
        arms: dict[str, list[tuple[str, float]]] = {}
        if mode in ("bm25", "hybrid"):
            arms["lexical"] = self.lexical.search(query, self.candidates_per_arm)
        if mode in ("vector", "hybrid"):
            q_vec = self.embedder.encode([query])[0]
            arms["vector"] = self.vectors.search(q_vec, self.candidates_per_arm)

        fused = rrf_fuse(arms, k=self.rrf_k)
        if not fused:
            return []

        # How many candidates survive to hydration
        take = max(top_k, self.rerank_candidates) if rerank else top_k
        candidates = fused[:take]

        chunk_map = self._hydrate(session, [c.chunk_id for c in candidates])

        hits: list[SearchHit] = []
        for cand in candidates:
            chunk = chunk_map.get(cand.chunk_id)
            if chunk is None:  # index/db drift; skip defensively
                continue
            hits.append(
                SearchHit(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    document_title=chunk.document.title,
                    position=chunk.position,
                    text=chunk.text,
                    score=cand.score,
                    lexical_rank=cand.ranks.get("lexical"),
                    vector_rank=cand.ranks.get("vector"),
                )
            )

        if rerank and hits:
            scores = self.reranker.score(query, [h.text for h in hits])
            for hit, s in zip(hits, scores):
                hit.rerank_score = s
            hits.sort(key=lambda h: h.rerank_score or 0.0, reverse=True)

        return hits[:top_k]

    @staticmethod
    def _hydrate(session: Session, chunk_ids: list[str]) -> dict[str, Chunk]:
        if not chunk_ids:
            return {}
        rows = session.execute(
            select(Chunk).options(joinedload(Chunk.document)).where(Chunk.id.in_(chunk_ids))
        ).scalars().all()
        return {c.id: c for c in rows}
