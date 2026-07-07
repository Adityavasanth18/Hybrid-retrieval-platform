import numpy as np

from app.services.cache import InMemoryCache, SearchCache
from app.services.fusion import rrf_fuse
from app.services.lexical import InMemoryLexicalIndex
from app.services.vector_index import NumpyVectorIndex


# ── RRF ──────────────────────────────────────────────────────────


def test_rrf_rewards_agreement():
    lists = {
        "lexical": [("a", 9.0), ("b", 8.0), ("c", 7.0)],
        "vector": [("b", 0.9), ("d", 0.8), ("a", 0.7)],
    }
    fused = rrf_fuse(lists, k=60)
    ids = [h.chunk_id for h in fused]
    # b (rank 2 + rank 1) and a (rank 1 + rank 3) appear in BOTH lists → top-2
    assert set(ids[:2]) == {"a", "b"}
    # b: 1/62 + 1/61 > a: 1/61 + 1/63
    assert ids[0] == "b"


def test_rrf_records_per_list_ranks():
    fused = rrf_fuse({"lexical": [("x", 1.0)], "vector": [("x", 1.0), ("y", 0.5)]})
    x = next(h for h in fused if h.chunk_id == "x")
    assert x.ranks == {"lexical": 1, "vector": 1}
    y = next(h for h in fused if h.chunk_id == "y")
    assert y.ranks == {"vector": 2}


def test_rrf_deterministic_tie_break():
    fused = rrf_fuse({"lexical": [("b", 1.0)], "vector": [("a", 1.0)]})
    assert [h.chunk_id for h in fused] == ["a", "b"]  # equal score → id order


# ── BM25 in-memory ───────────────────────────────────────────────


def test_bm25_ranks_matching_terms():
    idx = InMemoryLexicalIndex()
    idx.add("c1", "d1", "postgres btree index for range scans")
    idx.add("c2", "d2", "kafka partitions and consumer groups")
    idx.add("c3", "d1", "redis eviction policies like lru")
    hits = idx.search("postgres index", top_k=3)
    assert hits and hits[0][0] == "c1"


def test_bm25_delete_document_removes_all_its_chunks():
    idx = InMemoryLexicalIndex()
    idx.add("c1", "d1", "alpha beta gamma")
    idx.add("c2", "d1", "alpha delta")
    idx.add("c3", "d2", "alpha omega")
    idx.delete_document("d1")
    hits = idx.search("alpha", top_k=10)
    assert [h[0] for h in hits] == ["c3"]
    assert idx.size == 1


# ── Vector index ─────────────────────────────────────────────────


def _unit(v):
    v = np.array(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_vector_search_orders_by_cosine():
    idx = NumpyVectorIndex(dim=3)
    idx.add(["c1", "c2"], np.stack([_unit([1, 0, 0]), _unit([0, 1, 0])]), "d1")
    hits = idx.search(_unit([0.9, 0.1, 0]), top_k=2)
    assert hits[0][0] == "c1"
    assert hits[0][1] > hits[1][1]


def test_vector_tombstone_delete_and_persistence(tmp_path):
    idx = NumpyVectorIndex(dim=3)
    idx.add(["c1"], _unit([1, 0, 0]).reshape(1, -1), "d1")
    idx.add(["c2"], _unit([0, 1, 0]).reshape(1, -1), "d2")
    idx.delete_document("d1")
    assert idx.size == 1
    assert [h[0] for h in idx.search(_unit([1, 0, 0]), top_k=5)] == ["c2"]

    idx.save(tmp_path)
    fresh = NumpyVectorIndex(dim=3)
    fresh.load(tmp_path)
    assert fresh.size == 1
    assert [h[0] for h in fresh.search(_unit([0, 1, 0]), top_k=5)] == ["c2"]


# ── Cache versioning ─────────────────────────────────────────────


def test_cache_version_bump_invalidates_keys():
    cache = SearchCache(InMemoryCache(), ttl=60)
    key1 = cache.key("q", "hybrid", 10, False)
    cache.set(key1, [{"x": 1}])
    assert cache.get(key1) == [{"x": 1}]

    cache.invalidate_all()  # ingestion happened
    key2 = cache.key("q", "hybrid", 10, False)
    assert key2 != key1          # same query now maps to a new key
    assert cache.get(key2) is None
