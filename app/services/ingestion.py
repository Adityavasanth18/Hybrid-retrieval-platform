"""Ingestion pipeline: parse → chunk → persist → index → invalidate cache.

Incremental reindexing contract:
  * content_hash (sha256 of parsed text) detects real changes;
    re-ingesting identical content is a no-op.
  * On change, ONLY that document's chunks are deleted from both
    indexes and re-indexed — never a full rebuild.
  * Every mutation bumps the cache index_version.
"""

from __future__ import annotations

import hashlib

import structlog
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import Chunk, Document
from app.services.cache import SearchCache
from app.services.chunking import chunk_text
from app.services.embeddings import EmbeddingProvider
from app.services.lexical import LexicalIndex
from app.services.vector_index import VectorIndex

logger = structlog.get_logger(__name__)


class IngestionService:
    def __init__(
        self,
        lexical: LexicalIndex,
        vectors: VectorIndex,
        embedder: EmbeddingProvider,
        cache: SearchCache,
        chunk_size_words: int = 220,
        chunk_overlap_words: int = 40,
        embed_batch_size: int = 64,
    ) -> None:
        self.lexical = lexical
        self.vectors = vectors
        self.embedder = embedder
        self.cache = cache
        self.chunk_size_words = chunk_size_words
        self.chunk_overlap_words = chunk_overlap_words
        self.embed_batch_size = embed_batch_size

    # ── public API ───────────────────────────────────────────────

    def ingest_text(
        self,
        session: Session,
        title: str,
        text: str,
        source: str = "api",
        content_type: str = "text/plain",
    ) -> Document:
        content_hash = hashlib.sha256(text.encode()).hexdigest()

        existing = session.execute(
            select(Document).where(Document.title == title, Document.source == source)
        ).scalars().first()

        if existing is not None:
            if existing.content_hash == content_hash and existing.status == "indexed":
                logger.info("ingest_noop_unchanged", document_id=existing.id, title=title)
                return existing
            return self._reindex_document(session, existing, text, content_hash)

        doc = Document(
            title=title, source=source, content_type=content_type,
            content_hash=content_hash, status="pending",
        )
        session.add(doc)
        session.flush()  # assign doc.id
        self._index_document(session, doc, text)
        session.commit()
        return doc

    def delete_document(self, session: Session, document_id: str) -> bool:
        doc = session.get(Document, document_id)
        if doc is None:
            return False
        self.lexical.delete_document(document_id)
        self.vectors.delete_document(document_id)
        session.delete(doc)  # chunks cascade
        session.commit()
        self.cache.invalidate_all()
        logger.info("document_deleted", document_id=document_id)
        return True

    def stats(self, session: Session) -> dict:
        n_docs = session.execute(select(func.count(Document.id))).scalar_one()
        n_chunks = session.execute(select(func.count(Chunk.id))).scalar_one()
        return {
            "documents": int(n_docs),
            "chunks": int(n_chunks),
            "lexical_size": self.lexical.size,
            "vector_size": self.vectors.size,
            "index_version": self.cache.index_version,
        }

    # ── internals ────────────────────────────────────────────────

    def _reindex_document(
        self, session: Session, doc: Document, text: str, content_hash: str
    ) -> Document:
        logger.info("incremental_reindex_start", document_id=doc.id, title=doc.title)
        self.lexical.delete_document(doc.id)
        self.vectors.delete_document(doc.id)
        for chunk in list(doc.chunks):
            session.delete(chunk)
        session.flush()
        doc.content_hash = content_hash
        doc.status = "pending"
        self._index_document(session, doc, text)
        session.commit()
        return doc

    def _index_document(self, session: Session, doc: Document, text: str) -> None:
        try:
            pieces = chunk_text(text, self.chunk_size_words, self.chunk_overlap_words)
            if not pieces:
                raise ValueError("Document produced zero chunks")

            chunks = [
                Chunk(document_id=doc.id, position=p.position, text=p.text, num_words=p.num_words)
                for p in pieces
            ]
            session.add_all(chunks)
            session.flush()  # assign chunk ids

            # Lexical
            for chunk in chunks:
                self.lexical.add(chunk.id, doc.id, chunk.text)

            # Vector (batched embedding)
            ids = [c.id for c in chunks]
            texts = [c.text for c in chunks]
            for i in range(0, len(texts), self.embed_batch_size):
                batch_ids = ids[i : i + self.embed_batch_size]
                vecs = self.embedder.encode(texts[i : i + self.embed_batch_size])
                self.vectors.add(batch_ids, vecs, doc.id)

            self.lexical.refresh()
            doc.num_chunks = len(chunks)
            doc.status = "indexed"
            self.cache.invalidate_all()
            logger.info("document_indexed", document_id=doc.id, chunks=len(chunks))
        except Exception:
            doc.status = "failed"
            logger.exception("document_index_failed", document_id=doc.id)
            raise
