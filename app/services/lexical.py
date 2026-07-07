"""Lexical retrieval (BM25) behind a common interface.

* OpenSearchLexicalIndex — production path; BM25 is OpenSearch's default
  similarity. Supports per-document delete → incremental reindexing.
* InMemoryLexicalIndex — rank-bm25 based; used in tests and single-node
  local runs with zero infra.
"""

from __future__ import annotations

import re
from typing import Protocol

import structlog

logger = structlog.get_logger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class LexicalIndex(Protocol):
    def add(self, chunk_id: str, document_id: str, text: str) -> None: ...
    def delete_document(self, document_id: str) -> None: ...
    def search(self, query: str, top_k: int) -> list[tuple[str, float]]: ...
    def refresh(self) -> None: ...
    @property
    def size(self) -> int: ...


class InMemoryLexicalIndex:
    """BM25 (Okapi) over an in-process corpus. Rebuilds lazily on search."""

    def __init__(self) -> None:
        self._docs: dict[str, tuple[str, list[str]]] = {}  # chunk_id -> (document_id, tokens)
        self._bm25 = None
        self._order: list[str] = []
        self._dirty = True

    def add(self, chunk_id: str, document_id: str, text: str) -> None:
        self._docs[chunk_id] = (document_id, tokenize(text))
        self._dirty = True

    def delete_document(self, document_id: str) -> None:
        self._docs = {cid: v for cid, v in self._docs.items() if v[0] != document_id}
        self._dirty = True

    def refresh(self) -> None:
        from rank_bm25 import BM25Okapi

        self._order = list(self._docs.keys())
        corpus = [self._docs[cid][1] for cid in self._order]
        self._bm25 = BM25Okapi(corpus) if corpus else None
        self._dirty = False

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        if self._dirty:
            self.refresh()
        if self._bm25 is None:
            return []
        q_tokens = set(tokenize(query))
        scores = self._bm25.get_scores(list(q_tokens))
        # Filter on term containment, not score>0: BM25 IDF can be ~0 for
        # terms present in (nearly) every doc of a tiny corpus.
        ranked = [
            (cid, float(s))
            for cid, s in zip(self._order, scores)
            if q_tokens & set(self._docs[cid][1])
        ]
        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    @property
    def size(self) -> int:
        return len(self._docs)


class OpenSearchLexicalIndex:
    """OpenSearch-backed BM25. The index stores chunk text + document_id."""

    MAPPING = {
        "settings": {"index": {"number_of_shards": 1, "number_of_replicas": 0}},
        "mappings": {
            "properties": {
                "document_id": {"type": "keyword"},
                "text": {"type": "text", "analyzer": "english"},
            }
        },
    }

    def __init__(self, url: str, index_name: str = "chunks") -> None:
        from opensearchpy import OpenSearch

        self._client = OpenSearch(hosts=[url], timeout=30)
        self._index = index_name
        if not self._client.indices.exists(index=self._index):
            self._client.indices.create(index=self._index, body=self.MAPPING)
            logger.info("opensearch_index_created", index=self._index)

    def add(self, chunk_id: str, document_id: str, text: str) -> None:
        self._client.index(
            index=self._index,
            id=chunk_id,
            body={"document_id": document_id, "text": text},
        )

    def bulk_add(self, rows: list[tuple[str, str, str]]) -> None:
        """rows: (chunk_id, document_id, text). Uses the _bulk API."""
        from opensearchpy import helpers

        actions = (
            {
                "_index": self._index,
                "_id": chunk_id,
                "_source": {"document_id": document_id, "text": text},
            }
            for chunk_id, document_id, text in rows
        )
        helpers.bulk(self._client, actions)

    def delete_document(self, document_id: str) -> None:
        self._client.delete_by_query(
            index=self._index,
            body={"query": {"term": {"document_id": document_id}}},
            conflicts="proceed",
        )

    def refresh(self) -> None:
        self._client.indices.refresh(index=self._index)

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        resp = self._client.search(
            index=self._index,
            body={
                "size": top_k,
                "query": {"match": {"text": {"query": query, "operator": "or"}}},
                "_source": False,
            },
        )
        return [(hit["_id"], float(hit["_score"])) for hit in resp["hits"]["hits"]]

    @property
    def size(self) -> int:
        return int(self._client.count(index=self._index)["count"])


def build_lexical_index(backend: str, url: str, index_name: str) -> LexicalIndex:
    if backend == "opensearch":
        return OpenSearchLexicalIndex(url, index_name)
    if backend == "memory":
        return InMemoryLexicalIndex()
    raise ValueError(f"Unknown lexical backend: {backend}")
