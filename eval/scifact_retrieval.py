"""Retrieval benchmark on BEIR SciFact (5,183 abstracts, 300 test queries with expert relevance labels).

Compares BM25, dense, hybrid (RRF) and each of those + cross-encoder reranking, for every embedding model given.

    python -I eval/scifact_retrieval.py --data <dir containing scifact/> \
        --embedders databricks:databricks-gte-large-en ollama:nomic-embed-text --profile aiml

Writes results/scifact.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from rag.bm25 import BM25  # noqa: E402
from rag.embeddings import EmbeddingCache, make_embedder  # noqa: E402
from rag.metrics import mrr_at_k, ndcg_at_k, recall_at_k  # noqa: E402
from rag.rerank import CrossEncoderReranker  # noqa: E402
from rag.retriever import HybridRetriever  # noqa: E402
from rag.store import VectorStore  # noqa: E402


def load(data: Path):
    corpus = [json.loads(l) for l in open(data / "corpus.jsonl", encoding="utf-8")]
    queries = {q["_id"]: q["text"] for q in map(json.loads, open(data / "queries.jsonl", encoding="utf-8"))}
    qrels: dict[str, dict[str, int]] = {}
    with open(data / "qrels" / "test.tsv", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            qrels.setdefault(row["query-id"], {})[row["corpus-id"]] = int(row["score"])
    return corpus, {q: queries[q] for q in qrels}, qrels


class CachedReranker:
    """Score each (query, doc) pair once even when several modes rerank overlapping candidates."""

    def __init__(self, inner):
        self.inner, self.name, self.memo, self.pairs = inner, inner.name, {}, 0

    def score(self, query, passages):
        todo = [p for p in dict.fromkeys(passages) if (query, p) not in self.memo]
        if todo:
            for p, s in zip(todo, self.inner.score(query, todo)):
                self.memo[(query, p)] = float(s)
            self.pairs += len(todo)
        return [self.memo[(query, p)] for p in passages]


def evaluate(name, retriever, queries, qrels, ids, mode, qvecs=None, candidates=50):
    per_q, lat = [], []
    for qid, text in queries.items():
        t = time.perf_counter()
        res = retriever.search(text, k=candidates, mode=mode, candidates=candidates,
                               query_vector=None if qvecs is None else qvecs.get(qid))
        lat.append((time.perf_counter() - t) * 1000)
        ranked = [ids[h.idx] for h in res.hits]
        per_q.append((ndcg_at_k(ranked, qrels[qid], 10), mrr_at_k(ranked, qrels[qid], 10),
                      recall_at_k(ranked, qrels[qid], 10), recall_at_k(ranked, qrels[qid], candidates)))
    m = [statistics.mean(c) for c in zip(*per_q)]
    row = {"system": name, "mode": mode, "ndcg@10": round(m[0], 4), "mrr@10": round(m[1], 4),
           "recall@10": round(m[2], 4), f"recall@{candidates}": round(m[3], 4),
           "latency_ms_p50": round(statistics.median(lat), 1)}
    print(f"  {name:<44} nDCG@10 {row['ndcg@10']:.4f}  R@10 {row['recall@10']:.4f}  "
          f"R@{candidates} {row[f'recall@{candidates}']:.4f}  {row['latency_ms_p50']:.0f} ms", flush=True)
    return row, [p[0] for p in per_q]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--embedders", nargs="+", default=["databricks:databricks-gte-large-en"])
    ap.add_argument("--profile", default=None, help="Databricks CLI profile")
    ap.add_argument("--reranker", default="cross-encoder/ms-marco-MiniLM-L6-v2")
    ap.add_argument("--candidates", type=int, default=50)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "scifact.json")
    args = ap.parse_args()

    corpus, queries, qrels = load(args.data / "scifact")
    ids = [d["_id"] for d in corpus]
    texts = [(d["title"] + "\n" + d["text"]).strip() for d in corpus]
    print(f"SciFact: {len(texts)} docs, {len(queries)} test queries", flush=True)

    t0 = time.perf_counter()
    bm25 = BM25(texts)
    print(f"BM25 index built in {time.perf_counter() - t0:.1f} s", flush=True)
    reranker = CachedReranker(CrossEncoderReranker(args.reranker))
    cache = EmbeddingCache(ROOT / ".cache" / "embeddings.sqlite")
    rows, per_query = [], {}
    cand = args.candidates

    embed_costs = {}

    def save():
        args.out.parent.mkdir(exist_ok=True)
        args.out.write_text(encoding="utf-8", data=json.dumps({
            "dataset": "BEIR SciFact (test split)", "docs": len(texts), "queries": len(queries),
            "reranker": "cross-encoder/ms-marco-MiniLM-L6-v2" if "reranker" in args.reranker.lower() else args.reranker, "rerank_candidates": cand, "rerank_pairs_scored": reranker.pairs,
            "embedding_runs": embed_costs, "results": rows, "per_query_ndcg@10": per_query}, indent=1))

    lexical = HybridRetriever(texts, bm25, store=None, embedder=None, reranker=reranker)
    for mode in ("bm25", "bm25_rerank"):
        label = "BM25" + (" + rerank" if mode.endswith("rerank") else "")
        row, pq = evaluate(label, lexical, queries, qrels, ids, mode, candidates=cand)
        rows.append(row); per_query[label] = pq; save()

    for spec in args.embedders:
        kw = {"profile": args.profile} if spec.startswith("databricks") and args.profile else {}
        last = [0.0]

        def progress(done, total):
            if time.perf_counter() - last[0] > 30 or done == total:
                last[0] = time.perf_counter()
                print(f"    embedding {done}/{total}", flush=True)

        emb = make_embedder(spec, cache=cache, progress=progress, **kw)
        t0 = time.perf_counter()
        vecs = emb.embed_documents(texts)
        qvecs = dict(zip(queries, emb.embed_queries(list(queries.values()))))
        embed_costs[emb.name] = {"seconds": round(time.perf_counter() - t0, 1), "api_calls": emb.calls,
                                 "tokens": emb.tokens, "dim": int(vecs.shape[1])}
        print(f"{emb.name}: {vecs.shape} in {embed_costs[emb.name]['seconds']} s "
              f"({emb.calls} uncached calls, {emb.tokens} tokens)", flush=True)
        store = VectorStore("scifact", vecs.shape[1])
        store.recreate()
        store.upsert(vecs, [{"id": i} for i in ids])
        r = HybridRetriever(texts, bm25, store, emb, reranker)
        short = emb.name.split("/")[-1]
        for mode in ("dense", "hybrid", "dense_rerank", "hybrid_rerank"):
            label = {"dense": f"Dense ({short})", "hybrid": f"Hybrid: BM25 + {short} (RRF)",
                     "dense_rerank": f"Dense ({short}) + rerank",
                     "hybrid_rerank": f"Hybrid ({short}) + rerank"}[mode]
            row, pq = evaluate(label, r, queries, qrels, ids, mode, qvecs=qvecs, candidates=cand)
            row["embedder"] = emb.name
            rows.append(row); per_query[label] = pq; save()
        store.close()

    save()
    print("wrote", args.out)


if __name__ == "__main__":
    main()
