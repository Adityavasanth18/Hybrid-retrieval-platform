"""Vector similarity search behind a common interface.

* FaissVectorIndex — HNSW graph (approximate, sub-linear query time).
  Production path; supports save/load persistence.
* NumpyVectorIndex — exact brute-force cosine. Zero deps beyond numpy;
  the ground-truth oracle in tests and the ANN-recall baseline in
  benchmarks.

Deletion strategy: both indexes use tombstones (FAISS HNSW doesn't
support true deletes). Deleted ids are masked out of results; a full
rebuild (`/admin/reindex`) compacts the index.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import numpy as np
import structlog

logger = structlog.get_logger(__name__)


class VectorIndex(Protocol):
    def add(self, chunk_ids: list[str], vectors: np.ndarray, document_id: str) -> None: ...
    def delete_document(self, document_id: str) -> None: ...
    def search(self, query_vec: np.ndarray, top_k: int) -> list[tuple[str, float]]: ...
    def save(self, directory: Path) -> None: ...
    def load(self, directory: Path) -> None: ...
    @property
    def size(self) -> int: ...


class _BookKeeping:
    """Shared id ↔ row mapping with tombstones."""

    def __init__(self) -> None:
        self.chunk_ids: list[str] = []
        self.doc_of: list[str] = []
        self.deleted: set[int] = set()

    def add(self, chunk_ids: list[str], document_id: str) -> None:
        self.chunk_ids.extend(chunk_ids)
        self.doc_of.extend([document_id] * len(chunk_ids))

    def delete_document(self, document_id: str) -> int:
        n = 0
        for i, doc in enumerate(self.doc_of):
            if doc == document_id and i not in self.deleted:
                self.deleted.add(i)
                n += 1
        return n

    @property
    def live(self) -> int:
        return len(self.chunk_ids) - len(self.deleted)

    def to_json(self) -> dict:
        return {
            "chunk_ids": self.chunk_ids,
            "doc_of": self.doc_of,
            "deleted": sorted(self.deleted),
        }

    @classmethod
    def from_json(cls, data: dict) -> "_BookKeeping":
        bk = cls()
        bk.chunk_ids = data["chunk_ids"]
        bk.doc_of = data["doc_of"]
        bk.deleted = set(data["deleted"])
        return bk


class NumpyVectorIndex:
    """Exact cosine search. O(n·d) per query — fine up to ~100K chunks."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self._vectors = np.zeros((0, dim), dtype=np.float32)
        self._bk = _BookKeeping()

    def add(self, chunk_ids: list[str], vectors: np.ndarray, document_id: str) -> None:
        assert vectors.shape == (len(chunk_ids), self.dim)
        self._vectors = np.vstack([self._vectors, vectors.astype(np.float32)])
        self._bk.add(chunk_ids, document_id)

    def delete_document(self, document_id: str) -> None:
        n = self._bk.delete_document(document_id)
        logger.info("vector_tombstoned", backend="numpy", document_id=document_id, count=n)

    def search(self, query_vec: np.ndarray, top_k: int) -> list[tuple[str, float]]:
        if self._bk.live == 0:
            return []
        sims = self._vectors @ query_vec.astype(np.float32).ravel()
        order = np.argsort(-sims)
        out: list[tuple[str, float]] = []
        for idx in order:
            if int(idx) in self._bk.deleted:
                continue
            out.append((self._bk.chunk_ids[int(idx)], float(sims[int(idx)])))
            if len(out) >= top_k:
                break
        return out

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self._vectors)
        (directory / "meta.json").write_text(json.dumps(self._bk.to_json()))

    def load(self, directory: Path) -> None:
        if not (directory / "vectors.npy").exists():
            return
        self._vectors = np.load(directory / "vectors.npy")
        self._bk = _BookKeeping.from_json(json.loads((directory / "meta.json").read_text()))

    @property
    def size(self) -> int:
        return self._bk.live


class FaissVectorIndex:
    """FAISS HNSW over inner product (vectors are L2-normalized → cosine)."""

    def __init__(self, dim: int, m: int = 32, ef_construction: int = 200, ef_search: int = 64) -> None:
        import faiss

        self.dim = dim
        self._faiss = faiss
        self._index = faiss.IndexHNSWFlat(dim, m, faiss.METRIC_INNER_PRODUCT)
        self._index.hnsw.efConstruction = ef_construction
        self._index.hnsw.efSearch = ef_search
        self._bk = _BookKeeping()

    def add(self, chunk_ids: list[str], vectors: np.ndarray, document_id: str) -> None:
        assert vectors.shape == (len(chunk_ids), self.dim)
        self._index.add(np.ascontiguousarray(vectors.astype(np.float32)))
        self._bk.add(chunk_ids, document_id)

    def delete_document(self, document_id: str) -> None:
        n = self._bk.delete_document(document_id)
        logger.info("vector_tombstoned", backend="faiss", document_id=document_id, count=n)

    def search(self, query_vec: np.ndarray, top_k: int) -> list[tuple[str, float]]:
        if self._bk.live == 0:
            return []
        # over-fetch to survive tombstone masking
        k = min(top_k + len(self._bk.deleted), len(self._bk.chunk_ids))
        q = np.ascontiguousarray(query_vec.astype(np.float32).reshape(1, -1))
        scores, indices = self._index.search(q, k)
        out: list[tuple[str, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or int(idx) in self._bk.deleted:
                continue
            out.append((self._bk.chunk_ids[int(idx)], float(score)))
            if len(out) >= top_k:
                break
        return out

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self._faiss.write_index(self._index, str(directory / "faiss.index"))
        (directory / "meta.json").write_text(json.dumps(self._bk.to_json()))

    def load(self, directory: Path) -> None:
        path = directory / "faiss.index"
        if not path.exists():
            return
        self._index = self._faiss.read_index(str(path))
        self._bk = _BookKeeping.from_json(json.loads((directory / "meta.json").read_text()))

    @property
    def size(self) -> int:
        return self._bk.live


def build_vector_index(backend: str, dim: int) -> VectorIndex:
    if backend == "faiss":
        try:
            return FaissVectorIndex(dim)
        except ImportError:
            logger.warning("faiss_unavailable_falling_back_to_numpy")
            return NumpyVectorIndex(dim)
    if backend == "numpy":
        return NumpyVectorIndex(dim)
    raise ValueError(f"Unknown vector backend: {backend}")
