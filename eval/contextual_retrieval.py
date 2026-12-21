"""Contextual Retrieval: does it help on the handbook? Compares a plain index with a contextual one on the same 60
questions, the same chunks (identical ids) and the same embedder, for every retrieval mode.

    python -I eval/contextual_retrieval.py --baseline index --contextual index-contextual --profile aiml
Writes results/contextual_retrieval.json.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from rag.embeddings import EmbeddingCache, make_embedder  # noqa: E402
from rag.evaluation import retrieval_metrics  # noqa: E402
from rag.index import load_index  # noqa: E402
from rag.rerank import make_reranker  # noqa: E402

MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", type=Path, default=ROOT / "index")
    ap.add_argument("--contextual", type=Path, default=ROOT / "index-contextual")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--embedder", default="databricks:databricks-gte-large-en")
    ap.add_argument("--reranker", default="cross-encoder/ms-marco-MiniLM-L6-v2",
                    help="Hugging Face id / local path, or bedrock:<model id> for Amazon Bedrock Rerank")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "contextual_retrieval.json")
    args = ap.parse_args()

    qs = json.loads((ROOT / "eval" / "handbook_questions.json").read_text(encoding="utf-8"))["questions"]
    kw = {"profile": args.profile} if args.embedder.startswith("databricks") and args.profile else {}
    emb = make_embedder(args.embedder, cache=EmbeddingCache(ROOT / ".cache" / "embeddings.sqlite"), **kw)
    reranker = make_reranker(args.reranker)

    results, manifests = {}, {}
    for name, path in (("baseline", args.baseline), ("contextual", args.contextual)):
        index = load_index(path, emb, reranker)
        if name == "contextual" and not any(c.context for c in index.chunks):
            raise SystemExit(f"{path} has no chunk contexts: build it with --contextualize")
        manifests[name] = index.manifest
        results[name] = {m: retrieval_metrics(index, qs, m) for m in MODES}
        index.close()

    # Per-question movement of the source chunk under the final pipeline.
    b, c = results["baseline"]["hybrid_rerank"]["ranks"], results["contextual"]["hybrid_rerank"]["ranks"]
    big = 10 ** 6
    moved = {"improved": sum((y or big) < (x or big) for x, y in zip(b, c)),
             "worse": sum((y or big) > (x or big) for x, y in zip(b, c)),
             "same": sum((y or big) == (x or big) for x, y in zip(b, c))}

    print(f"\n{'mode':<15} {'':<11} hit@1   hit@5   hit@20  fail@20  MRR@10")
    for m in MODES:
        for name in ("baseline", "contextual"):
            r = results[name][m]
            print(f"{m:<15} {name:<11} {r['hit@1']:.3f}   {r['hit@5']:.3f}   {r['hit@20']:.3f}   "
                  f"{r['failure@20']:.3f}    {r['mrr@10']:.3f}")
    print("hybrid_rerank, source chunk rank per question:", moved)

    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(json.dumps({
        "questions": len(qs), "embedder": emb.name, "reranker": getattr(reranker, "name", None),
        "contextualizer": manifests["contextual"].get("contextual_retrieval"),
        "results": {n: {m: {k: v for k, v in r.items() if k != "ranks"} for m, r in res.items()}
                    for n, res in results.items()},
        "hybrid_rerank_rank_changes": moved,
        "ranks": {n: {m: r["ranks"] for m, r in res.items()} for n, res in results.items()},
    }, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
