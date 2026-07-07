# Hybrid Retrieval and Ranking Platform

A backend search system for technical documents that combines **BM25 lexical
search** and **vector semantic search**, fuses them with **Reciprocal Rank
Fusion**, and reranks the top candidates with a **cross-encoder** — with
async ingestion, incremental reindexing, Redis caching, and a benchmark
harness that measures real recall@k, MRR, and latency numbers instead of
hardcoding them.

Built to honestly back resume claims like:

> Built a FastAPI-based technical document retrieval platform that ingested
> 2,000+ documents, indexed 60K+ chunks, and served source-grounded results
> using hybrid BM25 and vector retrieval. Improved recall@10 by X% over
> vector-only retrieval and reduced p95 retrieval latency by Y% through
> reranking, Redis caching, async workers, and incremental reindexing.

**X and Y are not filled in above on purpose.** Run `make benchmark` and use
your own numbers — see [Benchmarking](#benchmarking).

---

## Architecture

```
                        ┌─────────────┐
   POST /documents ───▶ │  Ingestion  │
   POST /documents/     │  Service    │
        upload          └──────┬──────┘
                                │ parse → chunk → embed
                                ▼
                    ┌───────────────────────┐
                    │      PostgreSQL        │  ← source of truth
                    │  documents / chunks    │    (content-hash dedup)
                    └───────────┬────────────┘
                                │
                 ┌──────────────┴──────────────┐
                 ▼                              ▼
        ┌─────────────────┐           ┌──────────────────┐
        │   OpenSearch      │           │   FAISS (HNSW)    │
        │   BM25 index       │           │   vector index     │
        └────────┬─────────┘           └─────────┬─────────┘
                 │                              │
                 └──────────────┬───────────────┘
                                ▼
                    ┌───────────────────────┐
   GET /search ───▶ │   Retrieval Service    │
                    │  RRF fusion → rerank    │
                    └───────────┬────────────┘
                                │
                                ▼
                    ┌───────────────────────┐
                    │     Redis cache         │  (version-invalidated)
                    └───────────────────────┘
```

**Why hybrid, not just vector search?** Vector search is great at *semantic*
matches ("how does the DB avoid scanning every row") but weak on exact
terms, acronyms, and identifiers ("btree", "ECONNRESET", a function name).
BM25 is the reverse. Fusing both, then reranking the merged candidates with
a cross-encoder that reads query and passage together, consistently beats
either alone — that's the entire thesis this project is built to measure,
not assume.

**Why RRF instead of a weighted score blend?** BM25 scores and cosine
similarities live on incomparable scales (unbounded vs. [-1, 1]) that also
shift with corpus size and index config. RRF only uses *rank position*, so
no normalization or tuning is needed — see `app/services/fusion.py`.

**Why Postgres as source of truth, with OpenSearch/FAISS as derived
indexes?** It's what makes incremental reindexing safe: a document's
content-hash changing means "delete this doc's rows from both indexes,
recompute, re-add" — never a full rebuild. See `app/services/ingestion.py`.

---

## Project layout

```
app/
  api/           FastAPI routes + dependency container
  db/            SQLAlchemy models, session management
  schemas/       Pydantic request/response contracts
  services/       parsing, chunking, embeddings, lexical (BM25),
                  vector_index (FAISS), fusion (RRF), reranker,
                  cache, ingestion, retrieval  — the actual engine
  workers/       Celery app + async ingestion task
  main.py         app factory, request logging middleware
alembic/          DB migrations (source of truth for schema in prod)
benchmarks/
  corpus.py           synthetic labeled corpus generator (seeded, deterministic)
  run_benchmark.py    recall@k / MRR / latency harness, in-process or vs a live API
scripts/
  seed_corpus.py      bulk-load a large corpus (synthetic or real files) into a running API
tests/            28 tests: chunking, RRF, BM25, vector index, cache,
                  full ingestion/retrieval pipeline, API endpoints —
                  all fully offline (SQLite + in-memory backends)
docker-compose.yml  postgres, redis, opensearch, rabbitmq, api, worker
```

Every pluggable component (lexical index, vector index, embedder, reranker,
cache) is a small `Protocol` with two implementations: a real one
(OpenSearch, FAISS, sentence-transformers, cross-encoder, Redis) and a
lightweight offline one (in-memory BM25, numpy cosine, hashing embedder,
no-op reranker, in-memory cache). Same code path in prod and in tests —
`app/config.py` picks the backend per environment variable.

---

## Running it

### 1. Tests (no external services needed, ~1 second)

```bash
pip install -r requirements-dev.txt
make test
```

All 28 tests run against SQLite + in-memory backends. This is what CI
would run.

### 2. Full stack locally

```bash
cp .env.example .env
make up            # docker compose up: postgres, redis, opensearch, rabbitmq, api, worker
make migrate        # alembic upgrade head
```

Then:

```bash
# ingest a document
curl -X POST localhost:8000/documents \
  -H 'Content-Type: application/json' \
  -d '{"title": "Postgres Indexing", "text": "Postgres uses btree indexes..."}'

# hybrid search with reranking
curl 'localhost:8000/search?q=how+does+postgres+speed+up+lookups&mode=hybrid&rerank=true'

# corpus stats
curl localhost:8000/admin/stats
```

Interactive API docs: `http://localhost:8000/docs`

### 3. Seed it to resume scale

```bash
make seed   # 6 topics × 400 synthetic docs × ~28 paragraphs ≈ 2,400 docs, 60K+ chunks
```

Or, better for interviews — point it at real technical docs:

```bash
python scripts/seed_corpus.py --dir /path/to/real/docs --api http://localhost:8000
```

(Publicly downloadable RFCs, Kubernetes docs, or Postgres docs work well
and give you an honest "yes, these are real technical documents" answer.)

---

## Benchmarking

```bash
make benchmark          # in-process, real sentence-transformers + cross-encoder models
make benchmark-api       # latency-only, against your running docker-compose API
```

`make benchmark` builds the full pipeline in-process (real embedding model,
real reranker, FAISS, in-memory BM25 for speed), generates a seeded/labeled
synthetic corpus (`benchmarks/corpus.py` — 6 technical topics, each with
lexical-style and semantic-style queries with known relevant documents),
and measures four configurations on identical data:

| config | what it measures |
|---|---|
| `vector-only` | the baseline your improvement is measured against |
| `bm25-only` | lexical baseline |
| `hybrid` | RRF-fused BM25 + vector |
| `hybrid+rerank` | + cross-encoder reranking |

For each: **recall@10**, **recall broken out by query style** (lexical vs.
semantic — this is where hybrid's advantage shows up), **MRR@10**, and
**p50/p95 latency** (cold and cached).

The report prints a markdown table and computes the hybrid-vs-vector-only
recall delta directly — that's the number for your resume. Results are also
saved as JSON/markdown under `benchmarks/results/` so you have a
timestamped, reproducible record of exactly how the number was produced.

**Important honesty note:** the synthetic corpus is generated (not
human-annotated), so it's valid for *comparing configurations of this
system* — which is exactly what "improved recall@10 by X% over
vector-only" claims — but it is not a public benchmark like BEIR or MS
MARCO, and shouldn't be cited as if it were. If you want externally
comparable numbers, swap in a BEIR subset; the harness's metric functions
(`recall_at_k`, `mrr_at_k`) work on any (retrieved, relevant) pairs.

---

## Design notes / trade-offs worth knowing for an interview

- **Tombstone deletes in FAISS.** HNSW graphs don't support true point
  deletion, so deletes are masked (`_BookKeeping.deleted`) rather than
  physically removed. A full `/admin/reindex` (rebuild from Postgres) would
  compact this — not implemented, called out as a known gap rather than
  silently glossed over.
- **Async ingestion and the vector index.** The FAISS index lives
  in-process. In async mode, Celery workers build their own container and
  persist the index to disk (`vector_index_dir`) after each task; the API
  process would need to reload it periodically to see async-ingested
  vectors. Documented in `app/workers/tasks.py`. For a single-node
  deployment, synchronous ingestion (default) sidesteps this entirely.
- **Cache invalidation is coarse-grained.** Any ingestion/delete bumps a
  global `index_version`, invalidating *all* cached queries, not just
  affected ones. Simpler and safer than fine-grained invalidation; costs
  some avoidable cache misses on unrelated queries after a write.
- **RRF over learned fusion.** A learned re-ranking/fusion model would
  likely do better with enough labeled data, but RRF requires no training
  data and no tuning — the right choice at this project's scale, called out
  explicitly rather than presented as the only option.

---

## What's NOT included (by design)

No frontend, no auth, no multi-tenancy, no Kubernetes, no LangChain/agents.
This is a backend systems project — the goal is depth on retrieval,
indexing, and measurement, not surface area.
