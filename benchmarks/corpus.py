"""Labeled benchmark corpus generator.

Generates a deterministic (seeded) corpus of synthetic technical
documents across N topics, plus queries with known relevant documents:

  * Each topic gets `docs_per_topic` documents built from topic-specific
    vocabulary + shared filler prose (the filler creates realistic
    lexical noise so BM25 can't win trivially).
  * Each topic gets two query styles:
      - "lexical" queries reuse exact topic keywords (BM25-friendly)
      - "semantic" queries paraphrase the topic without its keywords
        (vector-friendly)
  * Relevance labels = all documents of the query's topic.

This makes recall@k measurable without human annotation. It is NOT a
public benchmark — use BEIR/MS MARCO subsets for externally comparable
numbers. It IS honest for A/B comparisons between configurations of
this system (vector-only vs hybrid vs hybrid+rerank), which is exactly
what the resume bullet claims.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

TOPICS: dict[str, dict] = {
    "postgres_indexing": {
        "keywords": ["btree", "postgres", "index", "vacuum", "query planner", "bitmap scan"],
        "sentences": [
            "The {kw0} structure in {kw1} accelerates equality and range lookups on large tables.",
            "Running {kw3} regularly prevents dead tuple bloat from degrading the {kw4}.",
            "A {kw5} is chosen when many rows match and random heap access would thrash the buffer cache.",
            "Composite indexes must match the leftmost prefix of the {kw4} predicates to be used.",
        ],
        "semantic_queries": [
            "how does the database speed up lookups on big tables",
            "why do deleted rows slow down my relational database over time",
        ],
        "lexical_queries": [
            "postgres btree index query planner",
            "vacuum dead tuples bitmap scan",
        ],
    },
    "kafka_streaming": {
        "keywords": ["kafka", "partition", "consumer group", "offset", "broker", "rebalance"],
        "sentences": [
            "Each {kw1} in {kw0} is an ordered, immutable log consumed independently.",
            "A {kw2} distributes {kw1}s across members; a {kw5} occurs when membership changes.",
            "Committing the {kw3} too early risks data loss; too late risks duplicate processing.",
            "The {kw4} replicates each {kw1} for durability across the cluster.",
        ],
        "semantic_queries": [
            "how do event streaming systems split work across many readers",
            "what happens when a message queue reader crashes mid processing",
        ],
        "lexical_queries": [
            "kafka consumer group rebalance",
            "partition offset commit broker",
        ],
    },
    "kubernetes_scheduling": {
        "keywords": ["kubernetes", "pod", "scheduler", "taint", "affinity", "eviction"],
        "sentences": [
            "The {kw2} in {kw0} filters and scores nodes before binding each {kw1}.",
            "A {kw3} repels {kw1}s unless they carry a matching toleration.",
            "Node {kw4} rules co-locate or spread {kw1}s across failure domains.",
            "Memory pressure triggers {kw5}, reclaiming resources by terminating low-priority {kw1}s.",
        ],
        "semantic_queries": [
            "how does the container orchestrator decide which machine runs a workload",
            "why did my container get killed when the node ran out of memory",
        ],
        "lexical_queries": [
            "kubernetes scheduler pod affinity",
            "taint toleration eviction",
        ],
    },
    "tcp_networking": {
        "keywords": ["tcp", "congestion window", "handshake", "retransmission", "ack", "slow start"],
        "sentences": [
            "The three-way {kw2} establishes sequence numbers before any {kw0} payload flows.",
            "{kw5} doubles the {kw1} each round trip until loss signals available capacity.",
            "A missing {kw4} triggers {kw3} after the timeout, shrinking the {kw1}.",
            "Selective {kw4}s let the sender retransmit only the truly lost segments.",
        ],
        "semantic_queries": [
            "how does a network protocol avoid overwhelming a slow link",
            "what happens when packets are lost during a reliable connection",
        ],
        "lexical_queries": [
            "tcp congestion window slow start",
            "retransmission ack handshake",
        ],
    },
    "redis_caching": {
        "keywords": ["redis", "ttl", "eviction policy", "cache stampede", "lru", "write-through"],
        "sentences": [
            "{kw0} stores hot keys in memory; each key's {kw1} bounds staleness.",
            "Under memory pressure the {kw2} decides victims, commonly approximate {kw4}.",
            "A {kw3} occurs when many clients recompute the same expired key simultaneously.",
            "{kw5} caching keeps the cache authoritative by updating it on every write.",
        ],
        "semantic_queries": [
            "how to stop many clients from recomputing the same expensive value at once",
            "how does an in-memory store choose what to throw away when full",
        ],
        "lexical_queries": [
            "redis ttl eviction lru",
            "cache stampede write-through",
        ],
    },
    "grpc_services": {
        "keywords": ["grpc", "protobuf", "deadline", "streaming rpc", "channel", "interceptor"],
        "sentences": [
            "{kw0} serializes messages with {kw1}, a compact binary schema-driven format.",
            "Propagating the {kw2} lets downstream services abort work the caller no longer needs.",
            "A {kw3} keeps one HTTP/2 connection open for many messages in either direction.",
            "An {kw5} wraps every call on a {kw4} for auth, retries, and metrics.",
        ],
        "semantic_queries": [
            "how do microservices cancel work when the caller gives up",
            "efficient binary communication between backend services",
        ],
        "lexical_queries": [
            "grpc protobuf deadline propagation",
            "streaming rpc channel interceptor",
        ],
    },
}

_FILLER = [
    "The engineering team reviewed the design document before the quarterly planning meeting.",
    "Monitoring dashboards showed steady traffic throughout the deployment window.",
    "The on-call rotation was updated after the postmortem action items were filed.",
    "Configuration values are loaded from the environment at service startup.",
    "Integration tests run in the continuous integration pipeline on every merge.",
    "The migration was rolled out gradually behind a feature flag.",
    "Capacity planning estimated growth based on the previous two quarters.",
    "Documentation was updated to reflect the new operational procedures.",
]


@dataclass(frozen=True)
class BenchDoc:
    doc_key: str      # stable key, e.g. "kafka_streaming-3"
    topic: str
    title: str
    text: str


@dataclass(frozen=True)
class BenchQuery:
    query: str
    topic: str
    style: str        # "lexical" | "semantic"
    relevant_doc_keys: frozenset[str] = field(default_factory=frozenset)


def generate_corpus(
    docs_per_topic: int = 6,
    paragraphs_per_doc: int = 4,
    seed: int = 13,
) -> tuple[list[BenchDoc], list[BenchQuery]]:
    rng = random.Random(seed)
    docs: list[BenchDoc] = []
    queries: list[BenchQuery] = []

    for topic, spec in TOPICS.items():
        kws = spec["keywords"]
        for d in range(docs_per_topic):
            paragraphs = []
            for _ in range(paragraphs_per_doc):
                sents = []
                for template in rng.sample(spec["sentences"], k=len(spec["sentences"])):
                    sents.append(template.format(**{f"kw{i}": kw for i, kw in enumerate(kws)}))
                sents.extend(rng.sample(_FILLER, k=3))
                rng.shuffle(sents)
                paragraphs.append(" ".join(sents))
            docs.append(
                BenchDoc(
                    doc_key=f"{topic}-{d}",
                    topic=topic,
                    title=f"{topic.replace('_', ' ').title()} — Note {d}",
                    text="\n\n".join(paragraphs),
                )
            )

        relevant = frozenset(f"{topic}-{d}" for d in range(docs_per_topic))
        for q in spec["lexical_queries"]:
            queries.append(BenchQuery(q, topic, "lexical", relevant))
        for q in spec["semantic_queries"]:
            queries.append(BenchQuery(q, topic, "semantic", relevant))

    rng.shuffle(docs)
    return docs, queries
