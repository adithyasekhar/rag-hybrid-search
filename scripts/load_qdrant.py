"""Copy an index's vectors from the embedded on-disk store into a Qdrant server (for the Docker deployment)."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import json  # noqa: E402

import numpy as np  # noqa: E402

from rag.index import COLLECTION  # noqa: E402
from rag.store import VectorStore  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--index", type=Path, required=True)
ap.add_argument("--url", default="http://localhost:6333")
args = ap.parse_args()
m = json.loads((args.index / "manifest.json").read_text(encoding="utf-8"))
src = VectorStore(COLLECTION, m["dim"], path=str(args.index / "qdrant"))
points, offset = [], None
while True:
    batch, offset = src.client.scroll(COLLECTION, limit=512, offset=offset, with_vectors=True, with_payload=True)
    points += batch
    if offset is None:
        break
points.sort(key=lambda p: int(p.id))
dst = VectorStore(COLLECTION, m["dim"], url=args.url)
dst.recreate()
dst.upsert(np.array([p.vector for p in points], dtype=np.float32), [p.payload for p in points])
print(f"copied {dst.count()} vectors to {args.url}")
