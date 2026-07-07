"""Application container.

One place where settings become live objects. Built once at startup,
stored on app.state, injected into routes via FastAPI dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import Request

from app.config import Settings, get_settings
from app.services.cache import SearchCache, build_cache
from app.services.embeddings import EmbeddingProvider, build_embedder
from app.services.ingestion import IngestionService
from app.services.lexical import LexicalIndex, build_lexical_index
from app.services.reranker import Reranker, build_reranker
from app.services.retrieval import RetrievalService
from app.services.vector_index import VectorIndex, build_vector_index


@dataclass
class Container:
    settings: Settings
    embedder: EmbeddingProvider
    lexical: LexicalIndex
    vectors: VectorIndex
    reranker: Reranker
    cache: SearchCache
    ingestion: IngestionService
    retrieval: RetrievalService


def build_container(settings: Settings | None = None) -> Container:
    s = settings or get_settings()

    embedder = build_embedder(s.embedding_backend, s.embedding_model, s.embedding_dim)
    lexical = build_lexical_index(s.lexical_backend, s.opensearch_url, s.opensearch_index)
    vectors = build_vector_index(s.vector_backend, embedder.dim)
    reranker = build_reranker(s.reranker_backend, s.reranker_model)
    cache = build_cache(s.cache_backend, s.redis_url, s.cache_ttl_seconds)

    ingestion = IngestionService(
        lexical, vectors, embedder, cache,
        chunk_size_words=s.chunk_size_words,
        chunk_overlap_words=s.chunk_overlap_words,
    )
    retrieval = RetrievalService(
        lexical, vectors, embedder, reranker, cache,
        candidates_per_arm=s.candidates_per_arm,
        rrf_k=s.rrf_k,
        rerank_candidates=s.rerank_candidates,
    )
    return Container(
        settings=s, embedder=embedder, lexical=lexical, vectors=vectors,
        reranker=reranker, cache=cache, ingestion=ingestion, retrieval=retrieval,
    )


def get_container(request: Request) -> Container:
    return request.app.state.container
