"""Chunk and embed the handbook into index/.

    python -I scripts/build_index.py --pages data/handbook/pages --profile aiml
    # Contextual Retrieval: Claude writes a context for every chunk before embedding
    python -I scripts/build_index.py --pages data/handbook/pages --profile aiml --index index-contextual \
        --contextualize claude-opus-5-5                                   # Claude API
    #   --contextualize anthropic.claude-opus-5-5 --aws-region us-east-2  # or Amazon Bedrock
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
ap.add_argument("--contextualize", default=None, metavar="CLAUDE_MODEL",
                help="enable Contextual Retrieval with this Claude model: claude-opus-5-5 (Claude API) or "
                     "anthropic.claude-opus-5-5 (Amazon Bedrock)")
ap.add_argument("--context-effort", default="low", help="effort for the context calls (low|medium|high)")
ap.add_argument("--aws-region", default=None, help="Bedrock region (default: AWS_REGION)")
ap.add_argument("--context-workers", type=int, default=8)
args = ap.parse_args()

last = [0.0]


def progress(done, total):
    if time.perf_counter() - last[0] > 15 or done == total:
        last[0] = time.perf_counter()
        print(time.strftime("%X"), f"embedded {done}/{total}", flush=True)


kw = {"profile": args.profile} if args.embedder.startswith("databricks") and args.profile else {}
emb = make_embedder(args.embedder, cache=EmbeddingCache(ROOT / ".cache" / "embeddings.sqlite"), progress=progress, **kw)
ctx = cache = None
if args.contextualize:
    from rag.contextualize import ClaudeContextualizer, ContextCache  # noqa: E402

    ctx = ClaudeContextualizer(args.contextualize, region=args.aws_region, effort=args.context_effort or None)
    cache = ContextCache(ROOT / ".cache" / "contexts.sqlite")
manifest = build_index(args.pages, args.index, emb, contextualizer=ctx, context_cache=cache,
                       context_workers=args.context_workers, progress=progress,
                       url_template=f"https://github.com/GSA-TTS/handbook/blob/{args.commit}/pages/{{path}}",
                       source=f"GSA-TTS/handbook@{args.commit} (public domain)")
manifest["embedding_api_calls"], manifest["embedding_tokens"] = emb.calls, emb.tokens
print(json.dumps(manifest, indent=2))
