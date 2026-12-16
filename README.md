# Hybrid-search RAG with checked citations

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-vectors-DC244C)
![Databricks](https://img.shields.io/badge/Databricks-GTE%20embeddings%20%2B%20LLMs-FF3621?logo=databricks&logoColor=white)
![Tests](https://img.shields.io/badge/tests-27%20passing-brightgreen)

Ask questions about a 235-page staff handbook and get answers where **every sentence has been checked against the
passage it cites**. Search combines keyword search (BM25) and meaning-based search (embeddings in Qdrant), merges
the two with reciprocal rank fusion, and reranks the merged results with a cross-encoder. When the handbook doesn't
contain the answer, the system says so instead of guessing.

All model calls go through my [LLM gateway](https://github.com/adithyasekhar/llm-gateway), so this project gets
the gateway's provider fallback, budgets, rate limits and cost tracking for free.

**Corpus:** the [GSA Technology Transformation Services handbook](https://github.com/GSA-TTS/handbook): 235 pages
on hiring, travel, security, tools, leave and engineering practice. It's a US Government work in the public domain,
pinned to commit `c220f93`.

## Results

### Handbook question answering

Evaluated on 60 questions (one per page, written by an LLM from a sampled passage, so each has a known source) and
20 hand-written questions the handbook does not answer. Answers are graded against reference answers by a judge
model. Raw output: [`results/handbook_eval.json`](results/handbook_eval.json).

![Handbook results](results/handbook.png)

| | First version | Final version |
|---|---|---|
| Correct | 66.7% | **80.0%** |
| Correct or partly correct | 88.3% | **96.7%** |
| Incorrect | 11.7% | **3.3%** |
| Unanswerable questions declined | 18/20* | **20/20** |
| Cost for all 80 questions (answer + check + judge) | $0.085 | $0.098 |

\* The two "misses" were my labelling errors: the handbook *does* explain how to get the DC guest Wi-Fi password and
lists the cafeteria's hours, and the system answered both correctly from those pages. They were replaced with two
questions on topics confirmed absent from the corpus.

**What changed between the versions.** Failure analysis of the first run showed that **5 of the 7 incorrect answers
were caused by the safety step itself.** Llama 4 often left its key sentences uncited (29 of 174 sentences), and the
checker deleted every uncited sentence, leaving only filler. Two changes fixed this:
1. A one-line format example in the prompt cut uncited sentences from 29 to 9.
2. **Citation repair:** instead of deleting an uncited sentence, the checker tests it against all retrieved passages
   and attaches the supporting one if there is one. This rescued the remaining 9.

Both changes went in together, so the improvement belongs to both. Final version: median 5.0 s per question (p95 8.7 s), most of it the two LLM calls and CPU reranking.

**Checking the checker.** I read 12 randomly chosen sentences the checker marked "supported" against the passages
they cite: all 12 were genuinely supported. The 6 sentences it rejected were small embellishments, such as "you can
join these channels by searching for them in Slack" when the passage only says the channels exist.

**Retrieval on the handbook** (is the passage the question was written from ranked first?):

| Mode | Hit@1 | Hit@5 | MRR@10 |
|---|---|---|---|
| BM25 | 61.7% | 85.0% | 0.714 |
| Dense (Databricks GTE-large) | 65.0% | 90.0% | 0.751 |
| Hybrid (RRF) | 68.3% | 93.3% | 0.784 |
| **Hybrid + cross-encoder rerank** | **76.7%** | 91.7% | **0.826** |

### Retrieval benchmark: BEIR SciFact

To check the search components on data with **expert relevance labels** (not my own), I ran every retrieval mode on
[SciFact](https://github.com/beir-cellar/beir): 300 scientific claims and 5,183 abstracts. Raw output:
[`results/scifact.json`](results/scifact.json).

![SciFact results](results/scifact.png)

| System | nDCG@10 | Recall@10 | Recall@50 |
|---|---|---|---|
| BM25 (mine, from scratch) | 0.686 | 0.817 | 0.894 |
| BM25 + rerank | 0.687 | 0.811 | 0.894 |
| **Dense: Databricks GTE-large** | **0.824** | **0.947** | **0.998** |
| Hybrid (RRF) | 0.795 | 0.914 | 0.990 |
| Dense + rerank | 0.720 | 0.870 | 0.998 |
| Hybrid + rerank | 0.700 | 0.835 | 0.990 |

Three findings, all the opposite of the handbook, and that is the point of running both:
- **Hybrid isn't automatically better.** Fusion helps when the two retrievers are roughly as good (handbook: 62%
  vs 65% hit@1, hybrid 68%). When one is far stronger (here 0.82 vs 0.69), equal-weight fusion drags the strong one
  down. A weighted fusion, or choosing per corpus, would be the next step.
- **The reranker hurts here.** `ms-marco-MiniLM` was trained on web search queries, and on scientific claims it
  reorders good dense results badly (0.824 → 0.720). On the handbook, the same model raised hit@1 from 68% to 77%.
  Rerankers need testing on your own data before you trust them.
- **Sanity checks:** my BM25 scores 0.686, close to the BEIR paper's BM25 (0.665), and BM25 + reranker gives 0.687,
  matching the paper's BM25 + cross-encoder figure (0.688). GTE's 0.824 is higher than many published zero-shot
  numbers; GTE's training mix may include SciFact's training split, so treat it as possibly not a zero-shot score.

Embedding the corpus took 1.6M tokens (about $0.21 at Databricks' list price). I stopped a planned comparison with a
local model (nomic-embed-text via Ollama) after the GTE runs finished, because it needed about 40 more minutes of CPU;
the script supports it (`--embedders ollama:nomic-embed-text`).

## How it works

```mermaid
flowchart LR
    Q[Question] --> B[BM25<br/>inverted index]
    Q --> E[Embed query<br/>Databricks GTE]
    E --> V[(Qdrant)]
    B --> F[Reciprocal rank fusion]
    V --> F
    F --> R[Cross-encoder rerank<br/>MiniLM, CPU]
    R -->|best score too low| N[Decline:<br/>no LLM call]
    R --> G[Generate with numbered sources<br/>via LLM gateway]
    G -->|NOT_IN_SOURCES| N2[Decline]
    G --> C[Check every sentence<br/>against its cited sources]
    C --> A[Answer: only verified sentences,<br/>each with its citation]
```

**Chunking** ([`rag/chunking.py`](rag/chunking.py)). Pages are split at headings, so a chunk never mixes two sections,
and each chunk keeps its heading path ("Equipment > Lost or stolen equipment > Access card"). Long sections are cut
into windows of whole paragraphs, up to 300 words with 50 words of overlap; very short sections merge into the next.
The site's template tags are cleaned up, but their useful content is kept: `{% slack_channel "outreach" %}` becomes
`#outreach`. The embedded text is prefixed with the page title and heading path, so a fragment like "submit it
within 5 days" still says what it's about. Result: 1,810 chunks, median 83 words.

**BM25** ([`rag/bm25.py`](rag/bm25.py)), written from scratch: an inverted index, Lucene's BM25 formula and
defaults (k1 = 1.2, b = 0.75), and Snowball stemming. On SciFact it scores 0.686 nDCG@10, close to the published
BM25 baseline of 0.665.

**Dense search.** Databricks `databricks-gte-large-en` (1024-d) in Qdrant, with cosine similarity. Embeddings are
cached in SQLite by content hash, so re-indexing only pays for changed text. The embedder paces itself to the
workspace's limits, which I measured: about 10 input texts per second, and a token-per-minute cap that blocks the
workspace for several minutes if exceeded.

**Fusion and reranking** ([`rag/fusion.py`](rag/fusion.py), [`rag/rerank.py`](rag/rerank.py)). Reciprocal rank
fusion (k = 60) needs no score calibration between BM25 and cosine scores. The top 30 fused candidates are rescored
by `cross-encoder/ms-marco-MiniLM-L6-v2`, which reads the question and passage together.

**Grounded answers** ([`rag/answer.py`](rag/answer.py)):
1. If even the best reranked passage scores below −4, decline without calling an LLM. This caught 7 of the 20
   unanswerable questions at no cost.
2. The answer model (route `smart`: Llama 4 Maverick on Databricks in these runs) may use only the numbered
   sources, must cite after every sentence, or reply `NOT_IN_SOURCES`.
3. A second model (route `open-weights`: GPT-OSS-120B) checks each sentence against exactly the sources it cites,
   and finds a source for uncited sentences. Sentences that fail are removed from the final answer, and the
   response lists every sentence with its verdict.

Every `/ask` response includes the final answer, the draft, each sentence's status and citations, the sources with
links to the exact handbook page, which model served each step, the cost, and a timing breakdown. See the example in
[`results/api_example.json`](results/api_example.json).

## Run it

```bash
pip install -r requirements-dev.txt
pytest                                                     # 27 tests, no network needed

python scripts/download_data.py --data data                # handbook (pinned commit) + SciFact
databricks auth login --profile aiml                       # or set DATABRICKS_HOST / DATABRICKS_TOKEN
python scripts/build_index.py --pages data/handbook/pages --profile aiml --index index

# The LLM gateway must be running (github.com/adithyasekhar/llm-gateway), then:
RAG_INDEX_DIR=index DATABRICKS_CONFIG_PROFILE=aiml GATEWAY_API_KEY=sk-demo-research \
  uvicorn --factory rag.api:create_app --port 8000

curl localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "How long do separated employees keep access to Employee Express?"}'
curl localhost:8000/search -H "Content-Type: application/json" -d '{"query": "lost laptop", "mode": "hybrid_rerank"}'

# Evaluations
python eval/scifact_retrieval.py --data data --embedders databricks:databricks-gte-large-en ollama:nomic-embed-text --profile aiml
python eval/make_handbook_questions.py --index index       # question set is already in eval/
python eval/handbook_qa.py --index index --profile aiml
python scripts/make_charts.py
```

**Docker:** `deploy/docker-compose.yml` runs the API with a Qdrant server; `scripts/load_qdrant.py` copies an index's
vectors into it.

## Limitations

- **The evaluation questions are LLM-generated** (60, one per page) and the judge is an LLM. The verifier and judge
  are the same model (GPT-OSS-120B), which may share blind spots. The 12-claim manual audit is a sanity check, not a
  measurement.
- **Retrieval hit rates on the handbook use one "correct" passage per question**, though some answers appear on more
  than one page. "Source page in top 5" is 98% for hybrid + rerank.
- **The Docker setup has not been run.** There's no Docker on the development machine. Everything else was run for
  real, including the live API shown above.
- **Reranking runs on CPU**, adding 1-2 s per question. A GPU, or reranking fewer candidates, would cut that.
- **Single-turn only:** no conversation memory and no streaming.

## Project layout

```
rag/
  chunking.py     markdown -> heading-aware chunks
  bm25.py         BM25 over an inverted index        text.py     tokenizer (stopwords + Snowball)
  embeddings.py   Databricks / Ollama embedders, rate-limit pacing, SQLite cache
  store.py        Qdrant wrapper (embedded or server)  fusion.py   reciprocal rank fusion
  rerank.py       cross-encoder reranker             retriever.py  the six retrieval modes
  answer.py       grounded generation + sentence-level citation checking
  llm.py          LLM gateway client                 index.py    build / load an index
  api.py          FastAPI: /search, /ask, /healthz
eval/             SciFact benchmark, question generation, handbook evaluation, question sets
scripts/          download data, build index, charts, Qdrant loader
results/          evaluation outputs and charts
tests/            27 tests
```
