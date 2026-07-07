"""Async ingestion task.

The worker process builds its own container (its own OpenSearch/Redis
clients and embedding model) — workers and API share state through
Postgres, OpenSearch, and Redis, never through process memory.

NOTE: the FAISS index lives in-process, so in async mode the vector
backend should be a shared/persisted index or the API should reload it
(`vector_index_dir`) on a schedule. For single-node deployments, sync
ingestion (ASYNC_INGESTION=false) avoids this entirely — a deliberate,
documented trade-off.
"""

from __future__ import annotations

import structlog

from app.api.deps import build_container
from app.db.models import Base
from app.db.session import get_engine, get_session
from app.workers.celery_app import celery_app

logger = structlog.get_logger(__name__)

_container = None


def _get_worker_container():
    global _container
    if _container is None:
        Base.metadata.create_all(get_engine())
        _container = build_container()
    return _container


@celery_app.task(bind=True, max_retries=3, retry_backoff=True, name="ingest_document")
def ingest_document_task(self, title: str, text: str, source: str = "api") -> dict:
    container = _get_worker_container()
    session_gen = get_session()
    session = next(session_gen)
    try:
        doc = container.ingestion.ingest_text(session, title=title, text=text, source=source)
        # persist vector index so the API can reload it
        from pathlib import Path

        container.vectors.save(Path(container.settings.vector_index_dir))
        return {"document_id": doc.id, "status": doc.status, "num_chunks": doc.num_chunks}
    except Exception as exc:
        logger.exception("ingest_task_failed", title=title)
        raise self.retry(exc=exc)
    finally:
        session_gen.close()
