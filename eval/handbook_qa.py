"""End-to-end evaluation on the handbook.

1. Retrieval: for each generated question, where does its source chunk rank under each retrieval mode?
2. Answers (hybrid + rerank, through the gateway): status, citation checks, cost, latency.
3. Correctness: a judge model compares each answer with the reference answer.
4. Declining: the 20 hand-written unanswerable questions should be declined; answerable ones should not.

    python -I eval/handbook_qa.py --profile aiml --reranker <hf id or path>
Writes results/handbook_eval.json.
"""
import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from rag.answer import Answerer  # noqa: E402
from rag.embeddings import EmbeddingCache, make_embedder  # noqa: E402
from rag.index import load_index  # noqa: E402
from rag.llm import GatewayClient, LLMError  # noqa: E402
from rag.rerank import CrossEncoderReranker  # noqa: E402

JUDGE = """Grade a handbook assistant's answer against a reference answer.
Question: {q}
Reference answer: {ref}
Assistant's answer: {ans}

Reply with JSON only: {{"grade": "correct" | "partial" | "incorrect", "reason": "<15 words>"}}
"correct": contains the key facts of the reference and nothing that contradicts it.
"partial": some key facts, or correct but missing something important.
"incorrect": wrong, contradicts the reference, or does not answer."""


def judge(llm, route, q, ref, ans):
    try:
        r = llm.chat(route, [{"role": "user", "content": JUDGE.format(q=q, ref=ref, ans=ans)}], max_tokens=800,
                     temperature=0)
    except LLMError as e:
        return "error", str(e), 0.0
    m = re.search(r"\{.*\}", r.text, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        d = {}
    return d.get("grade", "error"), d.get("reason", r.text[:100]), r.cost_usd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, default=ROOT / "index")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--embedder", default="databricks:databricks-gte-large-en")
    ap.add_argument("--reranker", default="cross-encoder/ms-marco-MiniLM-L6-v2")
    ap.add_argument("--answer-route", default="smart")
    ap.add_argument("--verify-route", default="open-weights")
    ap.add_argument("--judge-route", default="open-weights")
    ap.add_argument("--min-rerank-score", type=float, default=-4.0)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "handbook_eval.json")
    args = ap.parse_args()

    qs = json.loads((ROOT / "eval" / "handbook_questions.json").read_text(encoding="utf-8"))["questions"]
    unans = json.loads((ROOT / "eval" / "unanswerable.json").read_text(encoding="utf-8"))
    kw = {"profile": args.profile} if args.embedder.startswith("databricks") and args.profile else {}
    emb = make_embedder(args.embedder, cache=EmbeddingCache(ROOT / ".cache" / "embeddings.sqlite"), **kw)
    index = load_index(args.index, emb, CrossEncoderReranker(args.reranker))
    ids = [c.id for c in index.chunks]

    # 1. Retrieval
    retrieval = {}
    for mode in ("bm25", "dense", "hybrid", "hybrid_rerank"):
        ranks, doc_hits = [], []
        for q in qs:
            hits = index.retriever.search(q["question"], k=10, mode=mode).hits
            got = [ids[h.idx] for h in hits]
            ranks.append(got.index(q["source_chunk"]) + 1 if q["source_chunk"] in got else None)
            doc_hits.append(any(index.chunks[h.idx].doc == q["source_doc"] for h in hits[:5]))
        n = len(qs)
        retrieval[mode] = {"hit@1": round(sum(r == 1 for r in ranks) / n, 3),
                           "hit@5": round(sum(r is not None and r <= 5 for r in ranks) / n, 3),
                           "hit@10": round(sum(r is not None for r in ranks) / n, 3),
                           "mrr@10": round(sum(1 / r for r in ranks if r) / n, 3),
                           "source_page_in_top5": round(sum(doc_hits) / n, 3)}
        print(mode, retrieval[mode], flush=True)

    # 2-4. Answers
    llm = GatewayClient()
    answerer = Answerer(index, llm, answer_route=args.answer_route, verify_route=args.verify_route,
                        min_rerank_score=args.min_rerank_score)
    rows = []
    items = [(q, True) for q in qs] + [({"id": f"u{i + 1:03d}", "question": u, "reference": ""}, False)
                                       for i, u in enumerate(unans)]
    for q, answerable in items:
        t = time.perf_counter()
        a = answerer.ask(q["question"])
        row = {"id": q["id"], "answerable": answerable, "question": q["question"], "status": a.status,
               "decline_reason": a.decline_reason, "answer": a.answer, "draft": a.draft,
               "best_rerank_score": a.sources[0].rerank_score if a.sources else None,
               "sentences": [{"text": s.text, "citations": s.citations, "status": s.status, "reason": s.reason,
                              "repaired": s.repaired}
                             for s in a.sentences],
               "support_rate": a.support_rate, "served_by": a.served_by, "cost_usd": a.cost_usd,
               "latency_ms": round((time.perf_counter() - t) * 1000), "timings_ms": a.timings_ms,
               "source_chunk": q.get("source_chunk"),
               "source_cited": bool(q.get("source_chunk")) and any(
                   a.sources[c - 1].chunk_id == q["source_chunk"] for s in a.sentences if s.status == "supported"
                   for c in s.citations if 0 < c <= len(a.sources))}
        if answerable and a.status == "answered":
            row["grade"], row["grade_reason"], jc = judge(llm, args.judge_route, q["question"], q["reference"], a.answer)
            row["judge_cost_usd"] = jc
        rows.append(row)
        print(f"{q['id']} {a.status:<8} {a.decline_reason:<16} {row.get('grade', ''):<9} "
              f"{row['latency_ms']:>6} ms  {q['question'][:70]}", flush=True)

    A = [r for r in rows if r["answerable"]]
    U = [r for r in rows if not r["answerable"]]
    answered = [r for r in A if r["status"] == "answered"]
    sents = [s for r in rows for s in r["sentences"]]
    grades = [r.get("grade") for r in answered]
    summary = {
        "answerable_questions": len(A), "unanswerable_questions": len(U),
        "answered_rate": round(len(answered) / len(A), 3),
        "correct_rate_of_answerable": round(grades.count("correct") / len(A), 3),
        "correct_or_partial_rate_of_answerable": round((grades.count("correct") + grades.count("partial")) / len(A), 3),
        "correct_rate_of_answered": round(grades.count("correct") / max(len(answered), 1), 3),
        "incorrect_rate_of_answered": round(grades.count("incorrect") / max(len(answered), 1), 3),
        "unanswerable_declined_rate": round(sum(r["status"] == "declined" for r in U) / max(len(U), 1), 3),
        "decline_reasons": {k: sum(r["decline_reason"] == k for r in rows if r["status"] == "declined")
                            for k in ("low_relevance", "model_declined", "nothing_verified", "error")},
        "draft_sentences": len(sents),
        "draft_sentence_status": {k: sum(s["status"] == k for s in sents)
                                  for k in ("supported", "unsupported", "uncited", "bad_citation")},
        "citations_repaired_by_verifier": sum(bool(s.get("repaired")) for s in sents),
        "final_answers_with_every_sentence_verified": "100% by construction (unverified sentences are removed)",
        "answers_citing_the_source_chunk": round(sum(r["source_cited"] for r in answered) / max(len(answered), 1), 3),
        "latency_ms_p50": statistics.median(r["latency_ms"] for r in rows),
        "latency_ms_p95": sorted(r["latency_ms"] for r in rows)[int(0.95 * (len(rows) - 1))],
        "total_cost_usd": round(sum(r["cost_usd"] + r.get("judge_cost_usd", 0) for r in rows), 5),
        "served_by": {k: sorted({r["served_by"].get(k) for r in rows if r["served_by"].get(k)})
                      for k in ("answer", "verify")},
    }
    # How a pre-LLM relevance threshold would trade off (computed from the recorded best rerank scores).
    sweep = []
    for th in (-8, -6, -4, -2, 0, 2):
        sweep.append({"min_rerank_score": th,
                      "answerable_blocked": sum((r["best_rerank_score"] or -99) < th for r in A),
                      "unanswerable_blocked": sum((r["best_rerank_score"] or -99) < th for r in U)})
    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(encoding="utf-8", data=json.dumps({"index": index.manifest, "routes": {"answer": args.answer_route,
                                    "verify": args.verify_route, "judge": args.judge_route},
                                    "min_rerank_score": args.min_rerank_score, "retrieval": retrieval,
                                    "summary": summary, "threshold_sweep": sweep, "rows": rows},
                                   indent=1, ensure_ascii=False))
    print(json.dumps(summary, indent=1))
    index.close()


if __name__ == "__main__":
    main()
