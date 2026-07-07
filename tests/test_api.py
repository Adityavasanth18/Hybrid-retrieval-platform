def test_healthz(client):
    resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_ingest_search_roundtrip(client):
    resp = client.post(
        "/documents",
        json={"title": "gRPC Deadlines", "text": (
            "Propagating the grpc deadline lets downstream services abort work "
            "the caller no longer needs. Interceptors wrap every call on a channel "
            "for auth retries and metrics."
        )},
    )
    assert resp.status_code == 201
    body = resp.json()
    assert body["status"] == "indexed"
    assert body["num_chunks"] >= 1

    resp = client.get("/search", params={"q": "grpc deadline propagation", "mode": "hybrid", "k": 5})
    assert resp.status_code == 200
    data = resp.json()
    assert data["hits"]
    assert data["hits"][0]["document_title"] == "gRPC Deadlines"
    assert "x-request-id" in resp.headers


def test_upload_markdown_file(client):
    md = b"# Title\n\nSome **bold** text about opensearch analyzers and tokenization.\n- item one\n"
    resp = client.post(
        "/documents/upload",
        files={"file": ("notes.md", md, "text/markdown")},
    )
    assert resp.status_code == 201
    resp = client.get("/search", params={"q": "opensearch analyzers"})
    assert resp.json()["hits"]


def test_upload_unsupported_format_415(client):
    resp = client.post(
        "/documents/upload",
        files={"file": ("binary.bin", b"\x00\x01", "application/octet-stream")},
    )
    assert resp.status_code == 415


def test_list_and_delete_document(client):
    resp = client.post("/documents", json={"title": "Temp", "text": "Disposable content here."})
    doc_id = resp.json()["document_id"]

    docs = client.get("/documents").json()
    assert any(d["id"] == doc_id for d in docs)

    assert client.delete(f"/documents/{doc_id}").status_code == 204
    assert client.delete(f"/documents/{doc_id}").status_code == 404


def test_stats_endpoint(client):
    client.post("/documents", json={"title": "S", "text": "Stats content for counting chunks."})
    stats = client.get("/admin/stats").json()
    assert stats["documents"] >= 1
    assert stats["chunks"] >= 1
    assert stats["lexical_size"] == stats["chunks"]


def test_search_validation(client):
    assert client.get("/search").status_code == 422           # missing q
    assert client.get("/search", params={"q": "x", "k": 0}).status_code == 422
    assert client.get("/search", params={"q": "x", "mode": "bogus"}).status_code == 422
