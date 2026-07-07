"""Test fixtures.

The whole stack runs in-process: SQLite, in-memory BM25, numpy vectors,
hashing embeddings, in-memory cache, no-op reranker. No network, no
model downloads — the pipeline logic is what's under test.
"""

from __future__ import annotations

import os

import pytest

os.environ.update(
    ENV="test",
    DATABASE_URL="sqlite://",  # in-memory
    CACHE_BACKEND="memory",
    LEXICAL_BACKEND="memory",
    VECTOR_BACKEND="numpy",
    EMBEDDING_BACKEND="hashing",
    RERANKER_BACKEND="none",
    ASYNC_INGESTION="false",
)

from app.config import get_settings  # noqa: E402
from app.db.models import Base  # noqa: E402
from app.db.session import get_engine, reset_engine  # noqa: E402


@pytest.fixture()
def container():
    from app.api.deps import build_container

    get_settings.cache_clear()
    reset_engine()
    Base.metadata.create_all(get_engine())
    yield build_container()
    reset_engine()
    get_settings.cache_clear()


@pytest.fixture()
def session(container):
    from app.db.session import get_session

    gen = get_session()
    s = next(gen)
    yield s
    gen.close()


@pytest.fixture()
def client():
    from fastapi.testclient import TestClient

    from app.main import create_app

    get_settings.cache_clear()
    reset_engine()
    app = create_app()
    with TestClient(app) as c:
        yield c
    reset_engine()
    get_settings.cache_clear()


SAMPLE_DOCS = {
    "Postgres Indexing Guide": (
        "Postgres uses btree indexes to accelerate range scans and equality lookups. "
        "The query planner chooses a bitmap scan when many rows match the predicate. "
        "Regular vacuum operations remove dead tuples and keep index statistics fresh. "
        "Composite indexes require the leftmost prefix of columns to appear in the query."
    ),
    "Kafka Consumer Basics": (
        "Kafka partitions are ordered immutable logs distributed across brokers. "
        "A consumer group assigns partitions to members and rebalances on membership change. "
        "Committing offsets too early can lose data while late commits cause duplicates. "
        "Brokers replicate partitions for durability across the cluster."
    ),
    "Redis Caching Patterns": (
        "Redis keeps hot keys in memory and each key has a ttl bounding staleness. "
        "Under memory pressure the eviction policy such as lru selects victims. "
        "A cache stampede happens when many clients recompute one expired key together. "
        "Write-through caching updates the cache on every database write."
    ),
}


@pytest.fixture()
def seeded(container, session):
    for title, text in SAMPLE_DOCS.items():
        container.ingestion.ingest_text(session, title=title, text=text)
    return container
