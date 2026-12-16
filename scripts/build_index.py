"""Chunk and embed the handbook into index/.

    python -I scripts/build_index.py --pages data/handbook/pages --profile aiml
"""
import argparse
import logging
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from rag.embeddings import EmbeddingCache, make_embedder  # noqa: E402
from rag.index import build_index  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%X")
ap = argparse.ArgumentParser()
ap.add_argument("--pages", type=Path, required=True)
ap.add_argument("--index", type=Path, default=ROOT / "index")
ap.add_argument("--embedder", default="databricks:databricks-gte-large-en")
ap.add_argument("--profile", default=None)
ap.add_argument("--commit", default="c220f93")
args = ap.parse_args()

last = [0.0]


def progress(done, total):
    if time.perf_counter() - last[0] > 15 or done == total:
        last[0] = time.perf_counter()
        print(time.strftime("%X"), f"embedded {done}/{total}", flush=True)


kw = {"profile": args.profile} if args.embedder.startswith("databricks") and args.profile else {}
emb = make_embedder(args.embedder, cache=EmbeddingCache(ROOT / ".cache" / "embeddings.sqlite"), progress=progress, **kw)
manifest = build_index(args.pages, args.index, emb,
                       url_template=f"https://github.com/GSA-TTS/handbook/blob/{args.commit}/pages/{{path}}",
                       source=f"GSA-TTS/handbook@{args.commit} (public domain)")
manifest["embedding_api_calls"], manifest["embedding_tokens"] = emb.calls, emb.tokens
print(json.dumps(manifest, indent=2))
