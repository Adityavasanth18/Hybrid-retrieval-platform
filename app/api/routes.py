"""HTTP surface.

POST /documents          — ingest raw text (sync or async via Celery)
POST /documents/upload   — ingest a file (pdf / md / txt)
GET  /documents          — list documents
DELETE /documents/{id}   — delete + de-index
GET  /search             — retrieve (mode=bm25|vector|hybrid, rerank=bool)
GET  /admin/stats        — corpus + index stats
GET  /healthz            — liveness
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import Container, get_container
from app.db.models import Document
from app.db.session import get_session
from app.schemas.api import (
    DocumentOut,
    IndexStats,
    IngestResponse,
    IngestTextRequest,
    SearchMode,
    SearchResponse,
)
from app.services.parsing import UnsupportedFormatError, parse

router = APIRouter()


# ── Ingestion ────────────────────────────────────────────────────


@router.post("/documents", response_model=IngestResponse, status_code=201)
def ingest_text(
    payload: IngestTextRequest,
    container: Container = Depends(get_container),
    session: Session = Depends(get_session),
) -> IngestResponse:
    if container.settings.async_ingestion:
        from app.workers.tasks import ingest_document_task

        task = ingest_document_task.delay(payload.title, payload.text, payload.source)
        return IngestResponse(document_id="", status="queued", detail=f"task_id={task.id}")

    doc = container.ingestion.ingest_text(
        session, title=payload.title, text=payload.text, source=payload.source
    )
    return IngestResponse(document_id=doc.id, status=doc.status, num_chunks=doc.num_chunks)


@router.post("/documents/upload", response_model=IngestResponse, status_code=201)
async def ingest_file(
    file: UploadFile,
    container: Container = Depends(get_container),
    session: Session = Depends(get_session),
) -> IngestResponse:
    data = await file.read()
    try:
        text = parse(file.filename or "upload.txt", data, file.content_type)
    except UnsupportedFormatError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    if not text:
        raise HTTPException(status_code=422, detail="No extractable text in file")

    doc = container.ingestion.ingest_text(
        session,
        title=file.filename or "upload",
        text=text,
        source="upload",
        content_type=file.content_type or "application/octet-stream",
    )
    return IngestResponse(document_id=doc.id, status=doc.status, num_chunks=doc.num_chunks)


@router.get("/documents", response_model=list[DocumentOut])
def list_documents(
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    session: Session = Depends(get_session),
) -> list[DocumentOut]:
    docs = session.execute(
        select(Document).order_by(Document.created_at.desc()).limit(limit).offset(offset)
    ).scalars().all()
    return [DocumentOut.model_validate(d) for d in docs]


@router.delete("/documents/{document_id}", status_code=204)
def delete_document(
    document_id: str,
    container: Container = Depends(get_container),
    session: Session = Depends(get_session),
) -> None:
    if not container.ingestion.delete_document(session, document_id):
        raise HTTPException(status_code=404, detail="Document not found")


# ── Search ───────────────────────────────────────────────────────


@router.get("/search", response_model=SearchResponse)
def search(
    q: str = Query(..., min_length=1, max_length=1024),
    mode: SearchMode = Query("hybrid"),
    k: int = Query(10, ge=1, le=100),
    rerank: bool = Query(False),
    container: Container = Depends(get_container),
    session: Session = Depends(get_session),
) -> SearchResponse:
    return container.retrieval.search(session, query=q, mode=mode, top_k=k, rerank=rerank)


# ── Admin / health ───────────────────────────────────────────────


@router.get("/admin/stats", response_model=IndexStats)
def stats(
    container: Container = Depends(get_container),
    session: Session = Depends(get_session),
) -> IndexStats:
    return IndexStats(**container.ingestion.stats(session))


@router.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}
