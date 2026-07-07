"""Retrieval quality + latency benchmark.

Compares configurations on the SAME corpus and queries:

    vector-only          (the baseline your resume bullet compares against)
    bm25-only
    hybrid (RRF)
    hybrid + rerank

Metrics:
    recall@10  — fraction of relevant DOCUMENTS appearing in top-10 hits
    MRR@10     — mean reciprocal rank of the first relevant hit
    latency    — p50 / p95 per query (cold cache), plus cached p95

Usage (in-process, no services needed):
    python -m benchmarks.run_benchmark --docs-per-topic 8 --runs 3

Usage (against the live API):
    python -m benchmarks.run_benchmark --api http://localhost:8000

Output: JSON + a markdown table printed to stdout and written to
benchmarks/results/. THESE are the numbers you may cite. Nothing here
is hardcoded.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

RESULTS_DIR = Path(__file__).parent / "results"


# ── metrics ──────────────────────────────────────────────────────


def recall_at_k(retrieved_doc_keys: list[str], relevant: frozenset[str], k: int = 10) -> float:
    top = set(retrieved_doc_keys[:k])
    return len(top & relevant) / len(relevant) if relevant else 0.0


def mrr_at_k(retrieved_doc_keys: list[str], relevant: frozenset[str], k: int = 10) -> float:
    for rank, key in enumerate(retrieved_doc_keys[:k], start=1):
        if key in relevant:
            return 1.0 / rank
    return 0.0


def pctl(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    idx = min(int(round(p / 100 * (len(values) - 1))), len(values) - 1)
    return values[idx]


# ── in-process benchmark ─────────────────────────────────────────


def run_inprocess(docs_per_topic: int, runs: int, k: int, seed: int) -> dict:
    """Build the full pipeline in-process and measure every configuration."""
    # local imports so `--api` mode needs no app deps
    from app.db.models import Base
    from app.db.session import get_engine, get_session, reset_engine
    from app.api.deps import build_container
    from app.config import Settings
    from benchmarks.corpus import generate_corpus
    import os

    os.environ.setdefault("DATABASE_URL", "sqlite:///./benchmarks/bench.db")
    Path("./benchmarks/bench.db").unlink(missing_ok=True)
    reset_engine()

    settings = Settings(
        database_url=os.environ["DATABASE_URL"],
        cache_backend="memory",
        lexical_backend="memory",
        vector_backend="faiss",
        embedding_backend=os.environ.get("EMBEDDING_BACKEND", "sentence-transformers"),
        reranker_backend=os.environ.get("RERANKER_BACKEND", "cross-encoder"),
    )
    container = build_container(settings)
    Base.metadata.create_all(get_engine())

    docs, queries = generate_corpus(docs_per_topic=docs_per_topic, seed=seed)

    session = next(get_session())
    doc_key_of: dict[str, str] = {}  # document_id -> doc_key
    t0 = time.perf_counter()
    for bd in docs:
        doc = container.ingestion.ingest_text(session, title=bd.title, text=bd.text, source="bench")
        doc_key_of[doc.id] = bd.doc_key
    ingest_seconds = time.perf_counter() - t0

    configs = [
        ("vector-only", "vector", False),
        ("bm25-only", "bm25", False),
        ("hybrid", "hybrid", False),
        ("hybrid+rerank", "hybrid", True),
    ]

    results: dict[str, dict] = {}
    for name, mode, rerank in configs:
        recalls, mrrs, latencies = [], [], []
        by_style: dict[str, list[float]] = {"lexical": [], "semantic": []}
        for _ in range(runs):
            for bq in queries:
                container.cache.invalidate_all()  # force cold path
                t0 = time.perf_counter()
                resp = container.retrieval.search(
                    session, query=bq.query, mode=mode, top_k=k, rerank=rerank
                )
                latencies.append((time.perf_counter() - t0) * 1000)
                retrieved = [doc_key_of.get(h.document_id, "?") for h in resp.hits]
                r = recall_at_k(retrieved, bq.relevant_doc_keys, k)
                recalls.append(r)
                by_style[bq.style].append(r)
                mrrs.append(mrr_at_k(retrieved, bq.relevant_doc_keys, k))

        # cached latency: same query twice, measure the second
        cached_lat = []
        for bq in queries[:10]:
            container.retrieval.search(session, bq.query, mode, k, rerank)
            t0 = time.perf_counter()
            container.retrieval.search(session, bq.query, mode, k, rerank)
            cached_lat.append((time.perf_counter() - t0) * 1000)

        results[name] = {
            "recall_at_k": round(statistics.mean(recalls), 4),
            "recall_lexical_queries": round(statistics.mean(by_style["lexical"]), 4),
            "recall_semantic_queries": round(statistics.mean(by_style["semantic"]), 4),
            "mrr_at_k": round(statistics.mean(mrrs), 4),
            "latency_p50_ms": round(pctl(latencies, 50), 2),
            "latency_p95_ms": round(pctl(latencies, 95), 2),
            "cached_latency_p95_ms": round(pctl(cached_lat, 95), 2),
        }

    stats = container.ingestion.stats(session)
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "k": k,
        "runs": runs,
        "corpus": {
            "documents": stats["documents"],
            "chunks": stats["chunks"],
            "queries": len(queries),
            "ingest_seconds": round(ingest_seconds, 2),
        },
        "backends": {
            # actual live objects, not just the config — a configured backend
            # can silently fall back (e.g. faiss missing → numpy)
            "embeddings": type(container.embedder).__name__,
            "reranker": type(container.reranker).__name__,
            "vector": type(container.vectors).__name__,
        },
        "configs": results,
    }


# ── API-mode benchmark (quality requires doc_key mapping; latency only) ──


def run_against_api(base_url: str, runs: int, k: int, seed: int) -> dict:
    import urllib.request

    from benchmarks.corpus import generate_corpus

    _, queries = generate_corpus(seed=seed)
    latencies = []
    for _ in range(runs):
        for bq in queries:
            url = f"{base_url}/search?q={urllib.parse.quote(bq.query)}&mode=hybrid&k={k}"
            t0 = time.perf_counter()
            with urllib.request.urlopen(url, timeout=30) as r:
                r.read()
            latencies.append((time.perf_counter() - t0) * 1000)
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "mode": "api-latency-only",
        "latency_p50_ms": round(pctl(latencies, 50), 2),
        "latency_p95_ms": round(pctl(latencies, 95), 2),
        "queries": len(queries) * runs,
    }


# ── reporting ────────────────────────────────────────────────────


def render_markdown(report: dict) -> str:
    lines = [
        f"# Benchmark — {report['timestamp']}",
        "",
        f"Corpus: **{report['corpus']['documents']} docs / {report['corpus']['chunks']} chunks**, "
        f"{report['corpus']['queries']} labeled queries, k={report['k']}, runs={report['runs']}",
        f"Backends: embeddings=`{report['backends']['embeddings']}`, "
        f"reranker=`{report['backends']['reranker']}`, vector=`{report['backends']['vector']}`",
        "",
        "| config | recall@10 | recall (lexical q) | recall (semantic q) | MRR@10 | p50 ms | p95 ms | cached p95 ms |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, m in report["configs"].items():
        lines.append(
            f"| {name} | {m['recall_at_k']:.3f} | {m['recall_lexical_queries']:.3f} "
            f"| {m['recall_semantic_queries']:.3f} | {m['mrr_at_k']:.3f} "
            f"| {m['latency_p50_ms']} | {m['latency_p95_ms']} | {m['cached_latency_p95_ms']} |"
        )

    base = report["configs"].get("vector-only")
    hyb = report["configs"].get("hybrid")
    if base and hyb and base["recall_at_k"] > 0:
        delta = (hyb["recall_at_k"] - base["recall_at_k"]) / base["recall_at_k"] * 100
        lines += ["", f"**Hybrid vs vector-only recall@10: {delta:+.1f}%** ← this is your resume number."]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs-per-topic", type=int, default=8)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--api", type=str, default=None, help="Benchmark a live API instead")
    args = parser.parse_args()

    if args.api:
        report = run_against_api(args.api, args.runs, args.k, args.seed)
        print(json.dumps(report, indent=2))
        return

    report = run_inprocess(args.docs_per_topic, args.runs, args.k, args.seed)

    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = report["timestamp"].replace(":", "-")
    (RESULTS_DIR / f"report-{stamp}.json").write_text(json.dumps(report, indent=2))
    md = render_markdown(report)
    (RESULTS_DIR / f"report-{stamp}.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
