from tests.conftest import SAMPLE_DOCS


def test_ingest_creates_chunks_and_indexes(seeded, session):
    stats = seeded.ingestion.stats(session)
    assert stats["documents"] == 3
    assert stats["chunks"] >= 3
    assert stats["lexical_size"] == stats["chunks"]
    assert stats["vector_size"] == stats["chunks"]


def test_reingest_identical_content_is_noop(seeded, session):
    before = seeded.ingestion.stats(session)
    title, text = next(iter(SAMPLE_DOCS.items()))
    seeded.ingestion.ingest_text(session, title=title, text=text)
    after = seeded.ingestion.stats(session)
    assert after["documents"] == before["documents"]
    assert after["chunks"] == before["chunks"]
    assert after["index_version"] == before["index_version"]  # no cache invalidation


def test_incremental_reindex_on_content_change(seeded, session):
    before = seeded.ingestion.stats(session)
    doc = seeded.ingestion.ingest_text(
        session,
        title="Postgres Indexing Guide",
        text="Completely new content about postgres write ahead logging and checkpoints.",
    )
    after = seeded.ingestion.stats(session)
    assert after["documents"] == before["documents"]       # same doc, updated
    assert doc.status == "indexed"
    assert after["index_version"] > before["index_version"]  # cache invalidated
    # old content gone from lexical index
    hits = seeded.retrieval.search(session, "btree bitmap scan", mode="bm25", top_k=5)
    assert all(h.document_id != doc.id or "logging" in h.text for h in hits.hits)


def test_hybrid_search_returns_relevant_doc(seeded, session):
    resp = seeded.retrieval.search(session, "kafka consumer group rebalance", mode="hybrid", top_k=3)
    assert resp.hits
    assert resp.hits[0].document_title == "Kafka Consumer Basics"
    assert resp.cached is False
    # provenance: hybrid hits carry per-arm ranks
    assert resp.hits[0].lexical_rank is not None or resp.hits[0].vector_rank is not None


def test_modes_run_independently(seeded, session):
    for mode in ("bm25", "vector", "hybrid"):
        resp = seeded.retrieval.search(session, "redis eviction lru", mode=mode, top_k=3)
        assert resp.mode == mode
        assert resp.hits, f"{mode} returned nothing"


def test_search_cache_hit_and_invalidation(seeded, session):
    q = "postgres vacuum dead tuples"
    first = seeded.retrieval.search(session, q, mode="hybrid", top_k=3)
    second = seeded.retrieval.search(session, q, mode="hybrid", top_k=3)
    assert first.cached is False
    assert second.cached is True
    assert [h.chunk_id for h in first.hits] == [h.chunk_id for h in second.hits]

    # ingesting anything invalidates
    seeded.ingestion.ingest_text(session, title="New Doc", text="Fresh content about vacuum tuning.")
    third = seeded.retrieval.search(session, q, mode="hybrid", top_k=3)
    assert third.cached is False


def test_delete_document_removes_from_results(seeded, session):
    resp = seeded.retrieval.search(session, "cache stampede", mode="hybrid", top_k=3)
    doc_id = resp.hits[0].document_id
    assert seeded.ingestion.delete_document(session, doc_id)
    resp2 = seeded.retrieval.search(session, "cache stampede", mode="hybrid", top_k=3)
    assert all(h.document_id != doc_id for h in resp2.hits)


def test_rerank_path_runs(seeded, session):
    resp = seeded.retrieval.search(session, "kafka offsets", mode="hybrid", top_k=3, rerank=True)
    assert resp.reranked is True
    assert all(h.rerank_score is not None for h in resp.hits)
