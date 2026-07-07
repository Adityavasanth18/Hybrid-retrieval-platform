"""Request/response contracts for the public API."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


# ── Ingestion ────────────────────────────────────────────────────


class IngestTextRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=512)
    text: str = Field(..., min_length=1)
    source: str = "api"


class IngestResponse(BaseModel):
    document_id: str
    status: str
    num_chunks: int | None = None
    detail: str | None = None


class DocumentOut(BaseModel):
    id: str
    title: str
    source: str
    status: str
    num_chunks: int
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}


# ── Search ───────────────────────────────────────────────────────

SearchMode = Literal["bm25", "vector", "hybrid"]


class SearchHit(BaseModel):
    chunk_id: str
    document_id: str
    document_title: str
    position: int
    text: str
    score: float
    lexical_rank: int | None = None
    vector_rank: int | None = None
    rerank_score: float | None = None


class SearchResponse(BaseModel):
    query: str
    mode: SearchMode
    reranked: bool
    cached: bool
    took_ms: float
    hits: list[SearchHit]


# ── Admin / stats ────────────────────────────────────────────────


class IndexStats(BaseModel):
    documents: int
    chunks: int
    lexical_size: int
    vector_size: int
    index_version: int
