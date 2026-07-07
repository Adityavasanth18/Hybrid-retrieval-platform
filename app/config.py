"""Central application configuration.

Every backend service (Postgres, Redis, OpenSearch, RabbitMQ) and every
pluggable component (embeddings, lexical index, vector index, reranker,
cache) is selected via environment variables so the same codebase runs:

  * fully containerized via docker-compose (production-like), and
  * fully in-process with zero external services (tests / CI).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # ── Environment ─────────────────────────────────────────────
    env: Literal["local", "docker", "test"] = "local"
    log_level: str = "INFO"

    # ── Postgres ────────────────────────────────────────────────
    database_url: str = "postgresql+psycopg2://retrieval:retrieval@localhost:5432/retrieval"

    # ── Redis ───────────────────────────────────────────────────
    redis_url: str = "redis://localhost:6379/0"
    cache_backend: Literal["redis", "memory", "none"] = "redis"
    cache_ttl_seconds: int = 300

    # ── OpenSearch (BM25) ──────────────────────────────────────
    opensearch_url: str = "http://localhost:9200"
    opensearch_index: str = "chunks"
    lexical_backend: Literal["opensearch", "memory"] = "opensearch"

    # ── Vector index ────────────────────────────────────────────
    vector_backend: Literal["faiss", "numpy"] = "faiss"
    vector_index_dir: str = "./data/vector_index"

    # ── Embeddings ──────────────────────────────────────────────
    embedding_backend: Literal["sentence-transformers", "hashing"] = "sentence-transformers"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384  # must match the model; hashing backend uses it directly

    # ── Reranker ────────────────────────────────────────────────
    reranker_backend: Literal["cross-encoder", "none"] = "cross-encoder"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_candidates: int = 40  # candidates fed to the cross-encoder

    # ── Retrieval defaults ──────────────────────────────────────
    retrieve_top_k: int = 10
    candidates_per_arm: int = 50   # top-N pulled from each of BM25 / vector
    rrf_k: int = 60                # RRF smoothing constant

    # ── Chunking ────────────────────────────────────────────────
    chunk_size_words: int = 220
    chunk_overlap_words: int = 40

    # ── Celery / RabbitMQ ──────────────────────────────────────
    celery_broker_url: str = "amqp://guest:guest@localhost:5672//"
    celery_result_backend: str = "redis://localhost:6379/1"
    async_ingestion: bool = False  # True → ingestion endpoint enqueues a Celery task


@lru_cache
def get_settings() -> Settings:
    return Settings()
