"""Application entrypoint.

    uvicorn app.main:app --reload
"""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, Request

from app.api.deps import build_container
from app.api.routes import router
from app.config import get_settings
from app.db.models import Base
from app.db.session import get_engine
from app.logging import configure_logging

logger = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level)

    # In production, schema is managed by Alembic (`alembic upgrade head`).
    # create_all is a convenience for local/test runs and is idempotent.
    Base.metadata.create_all(get_engine())

    app.state.container = build_container(settings)
    logger.info(
        "startup_complete",
        env=settings.env,
        lexical=settings.lexical_backend,
        vector=settings.vector_backend,
        embeddings=settings.embedding_backend,
        cache=settings.cache_backend,
    )
    yield
    logger.info("shutdown")


def create_app() -> FastAPI:
    app = FastAPI(
        title="Hybrid Retrieval and Ranking Platform",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def request_logging(request: Request, call_next):
        request_id = str(uuid.uuid4())[:8]
        structlog.contextvars.bind_contextvars(request_id=request_id)
        started = time.perf_counter()
        response = await call_next(request)
        elapsed = (time.perf_counter() - started) * 1000
        logger.info(
            "http_request",
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            took_ms=round(elapsed, 2),
        )
        structlog.contextvars.clear_contextvars()
        response.headers["x-request-id"] = request_id
        return response

    app.include_router(router)
    return app


app = create_app()
