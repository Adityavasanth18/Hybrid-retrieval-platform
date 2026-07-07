"""Seed the running API with a large synthetic corpus.

    python scripts/seed_corpus.py --api http://localhost:8000 --docs-per-topic 400

6 topics × 400 docs = 2,400 documents. With 4 paragraphs/doc and
~220-word chunks, expect ~25-30 chunks/doc → 60K+ chunks at
--paragraphs 28 or more docs. Tune and check /admin/stats.

Better still: point --dir at a folder of REAL technical docs (RFCs,
Kubernetes docs, Postgres docs — all freely downloadable) and ingest
those. Real corpora make better interview stories than synthetic ones.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks.corpus import generate_corpus  # noqa: E402


def post_json(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--docs-per-topic", type=int, default=400)
    parser.add_argument("--paragraphs", type=int, default=28)
    parser.add_argument("--dir", type=str, default=None, help="Ingest real files from a directory instead")
    args = parser.parse_args()

    if args.dir:
        root = Path(args.dir)
        files = [p for p in root.rglob("*") if p.suffix.lower() in {".txt", ".md", ".markdown"}]
        print(f"Ingesting {len(files)} files from {root} ...")
        for i, path in enumerate(files, 1):
            post_json(
                f"{args.api}/documents",
                {"title": str(path.relative_to(root)), "text": path.read_text(errors="replace"), "source": "seed-dir"},
            )
            if i % 50 == 0:
                print(f"  {i}/{len(files)}")
        return

    docs, _ = generate_corpus(docs_per_topic=args.docs_per_topic, paragraphs_per_doc=args.paragraphs)
    print(f"Ingesting {len(docs)} synthetic documents ...")
    t0 = time.time()
    for i, d in enumerate(docs, 1):
        post_json(f"{args.api}/documents", {"title": d.title, "text": d.text, "source": "seed"})
        if i % 100 == 0:
            rate = i / (time.time() - t0)
            print(f"  {i}/{len(docs)}  ({rate:.1f} docs/s)")

    with urllib.request.urlopen(f"{args.api}/admin/stats") as resp:
        print("Final stats:", resp.read().decode())


if __name__ == "__main__":
    main()
