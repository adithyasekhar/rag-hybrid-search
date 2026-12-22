# Hybrid-search RAG with checked citations

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-vectors-DC244C)
![Databricks](https://img.shields.io/badge/Databricks-GTE%20embeddings%20%2B%20LLMs-FF3621?logo=databricks&logoColor=white)
![AWS](https://img.shields.io/badge/AWS-Bedrock%20%7C%20Lambda%20%7C%20API%20Gateway%20%7C%20S3-FF9900?logo=amazonwebservices&logoColor=white)
![Terraform](https://img.shields.io/badge/Terraform-IaC-7B42BC?logo=terraform&logoColor=white)
![Tests](https://img.shields.io/badge/tests-50%20passing-brightgreen)

Ask questions about a 235-page staff handbook and get answers where **every sentence has been checked against the
passage it cites**. Search combines keyword search (BM25) and meaning-based search (embeddings in Qdrant), merges
the two with reciprocal rank fusion, and reranks the merged results with a cross-encoder. When the handbook doesn't
contain the answer, the system says so instead of guessing.

**New: [Contextual Retrieval](#contextual-retrieval).** Before indexing, Claude writes a short context for every chunk
that places it within its page, and that context is indexed with the chunk for both BM25 and the embeddings. Measured
on the same 60 questions, it **did not help here** (hit@1 76.7% → 71.7% with reranking; the difference is within
noise), and the section below explains why. The API also
[deploys to AWS](#deploy-on-aws) with Terraform: a container on Lambda behind API Gateway with API keys and
throttling, the index in S3, and models on Bedrock.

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

## Contextual Retrieval

Following Anthropic's [Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval) write-up: a chunk
like "Submit it within 5 days" doesn't say what "it" is, so neither BM25 nor an embedding can match it to a question
about travel receipts. Before indexing, an LLM reads the **whole page** and writes one or two sentences situating
each chunk in it. That context is placed between the heading path and the chunk text, and the result is what gets
embedded and BM25-indexed ([`rag/contextualize.py`](rag/contextualize.py)).

- **Model:** Claude through the official Anthropic SDK, on either platform: a Bedrock ID (`anthropic.claude-opus-5-5`)
  uses `AnthropicBedrockMantle`, signed with the normal AWS credential chain; a plain ID (`claude-opus-5-5`) uses the
  Claude API (`ant auth login` or `ANTHROPIC_API_KEY`). No key is stored in the repo. The run below used Claude
  Opus 5.5 on the Claude API at `effort: low`.
- **Prompt caching:** the page goes first in the request and is marked cacheable. All chunks of a page are processed
  one after another, so every call after the first reads the page from the cache at about a tenth of the input
  price. The build reports cache-write and cache-read tokens and the estimated cost in `manifest.json`.
- **Rebuilds are free:** contexts are cached on disk by (model, page, chunk). A refused or failed call leaves that
  chunk without a context instead of failing the build, and failures are not cached, so the next build retries them.
- **Fair comparison:** chunking doesn't depend on the contexts, so the plain and contextual indexes have identical
  chunk ids, and both are evaluated on the same 60 questions with the same embedder and reranker
  ([`eval/contextual_retrieval.py`](eval/contextual_retrieval.py)). Besides hit@k and MRR, it reports Anthropic's
  metric, **failure@20**: the share of questions whose source chunk is not in the top 20.

### Result: no improvement on this corpus

| Mode | Index | Hit@1 | Hit@5 | Hit@20 | Failure@20 | MRR@10 |
|---|---|---|---|---|---|---|
| BM25 | plain | 61.7% | 85.0% | 91.7% | 8.3% | 0.714 |
| | contextual | 61.7% | 81.7% | 88.3% | 11.7% | 0.700 |
| Dense | plain | 65.0% | 90.0% | 96.7% | 3.3% | 0.751 |
| | contextual | 61.7% | 86.7% | 95.0% | 5.0% | 0.729 |
| Hybrid | plain | 68.3% | 93.3% | 100% | 0.0% | 0.782 |
| | contextual | 65.0% | 86.7% | 98.3% | 1.7% | 0.753 |
| Hybrid + rerank | plain | **76.7%** | 91.7% | 100% | 0.0% | **0.826** |
| | contextual | 71.7% | 90.0% | 100% | 0.0% | 0.805 |

1,810 chunks, 0 failed, 0 refused; Claude Opus 5.5 cost **$10.31** (5.6M tokens read from the prompt cache). Full
numbers and per-question ranks: [`results/contextual_retrieval.json`](results/contextual_retrieval.json).

**How big is the drop?** Small. With reranking, the right chunk moved up for 8 questions, down for 11 and stayed put
for 41. A sign test on 8 vs 11 gives p = 0.65, so with 60 questions this is indistinguishable from no effect. What
the data does rule out is the large gain Anthropic reported (a 35% cut in failure@20 from contexts alone): failure@20
was already 0% for the hybrid pipeline, so there was little left to fix.

**Why it didn't help here** (from inspecting the generated contexts):

- **The contexts are long relative to the chunks.** Median 56 words of context on an 83-word chunk, so about 40% of
  every embedded text is context. Anthropic's write-up assumes contexts of 50–100 *tokens* on much longer chunks.
- **Contexts on the same page look alike.** On average 69% of a context's words also appear in the contexts of its
  sibling chunks ("This chunk is from 18F's Corrective Action Plan responding to the October 2016 GSA Inspector
  General evaluation…"). That makes chunks of one page harder to tell apart, and the benchmark needs the exact
  source chunk.
- **Some contexts describe neighbouring sections** ("…and it precedes the list of TTS policy deliverables, such as
  internal project review, timekeeping controls…"), which lets a chunk match questions about content it doesn't
  contain. 114 of 1,810 contexts do this.
- **The handbook chunks mostly carry their own context already**: every chunk is indexed with its page title and
  heading path, so a fragment like "submit it within 5 days" already has "Travel › Receipts" attached.
- **The questions were generated from chunk text**, so they share wording with the chunk; anything that dilutes that
  wording costs points.

Contextual Retrieval should pay off where chunks lack titles and headings (PDFs, transcripts, code) and where they are
longer. The natural next experiment is a stricter prompt (one sentence, no description of other sections), which
would also cut the cost, since output tokens were 40% of it.

```bash
python -I scripts/build_index.py --pages data/handbook/pages --profile aiml --index index-contextual \
    --contextualize claude-opus-5-5                       # Claude API; or anthropic.claude-opus-5-5 --aws-region us-east-2
python -I eval/contextual_retrieval.py --baseline index --contextual index-contextual --profile aiml
```

**Also on Bedrock:** `--reranker bedrock:cohere.rerank-v3-5:0` swaps the cross-encoder for Amazon Bedrock Rerank
([`rag/rerank.py`](rag/rerank.py)), and `--embedder bedrock:amazon.titan-embed-text-v2:0` swaps Databricks GTE for
Titan Text Embeddings V2, which makes an all-AWS deployment possible.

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

## Failure scenarios

[`tests/test_live.py`](tests/test_live.py) runs the real server with an index on disk, and breaks the services it
depends on while people search. The models are stand-ins. The first run found five problems, now fixed:

| What happens | Before | Now |
|---|---|---|
| The embedding service is down or frozen | Every new search hung (over 15 s in the test) | Keyword search and reranking answer within seconds; the response says `"degraded": ["dense"]` |
| 40 people ask at once | Query embeddings queued at one a second; requests timed out | All 40 answered, each from the right page |
| The embedding service rejects one query | 500 error | That search uses keywords only; others are unaffected |
| The answer checker is down | "I couldn't find this in the handbook", though it was there | "The answer service is unavailable right now" |
| Dense-only search during an outage | Hung | 503 with `Retry-After` |
| The server is killed and restarted during an outage | Not tested | Questions asked before get the same results, from the cache |

The fallback is only for the API. Benchmarks stop on an error, so they can't publish numbers from half a search engine.

## Run it

```bash
pip install -r requirements-dev.txt
pytest                                                     # 50 tests, no network or cloud credentials needed

python scripts/download_data.py --data data                # handbook (pinned commit) + SciFact
databricks auth login --profile aiml                       # or set DATABRICKS_HOST / DATABRICKS_TOKEN
python scripts/build_index.py --pages data/handbook/pages --profile aiml --index index

# The LLM gateway must be running (github.com/adithyasekhar/llm-gateway), or set RAG_LLM=bedrock. Then:
RAG_INDEX_DIR=index DATABRICKS_CONFIG_PROFILE=aiml GATEWAY_API_KEY=sk-demo-research RAG_API_KEYS=dev-key-1 \
  uvicorn --factory rag.api:create_app --port 8000

curl localhost:8000/ask -H "x-api-key: dev-key-1" -H "Content-Type: application/json" \
  -d '{"question": "How long do separated employees keep access to Employee Express?"}'
curl localhost:8000/search -H "x-api-key: dev-key-1" -H "Content-Type: application/json" \
  -d '{"query": "lost laptop", "mode": "hybrid_rerank"}'

# Evaluations
python eval/scifact_retrieval.py --data data --embedders databricks:databricks-gte-large-en ollama:nomic-embed-text --profile aiml
python eval/make_handbook_questions.py --index index       # question set is already in eval/
python eval/handbook_qa.py --index index --profile aiml
python scripts/make_charts.py
```

**API keys.** `/search` and `/ask` require a key (`x-api-key` header or `Authorization: Bearer`), taken from
`RAG_API_KEYS` or a Secrets Manager secret (`RAG_API_KEYS_SECRET_ARN`). Keys are compared as SHA-256 digests in
constant time, and the app **refuses to start** with no keys configured rather than running open. `RAG_AUTH=off`
is for local development; on AWS, API Gateway checks the keys (`RAG_AUTH=api_gateway`). `/healthz` stays open.

**Docker:** `deploy/docker-compose.yml` runs the API with a Qdrant server; `scripts/load_qdrant.py` copies an index's
vectors into it. CI builds the image and loads the baked-in reranker on every push.

## Deploy on AWS

```mermaid
flowchart LR
    C[Client] -->|x-api-key| G[API Gateway<br/>usage plan: key, 2 rps, 500/day]
    G --> L[Lambda container<br/>FastAPI + Web Adapter]
    L -->|cold start| S[(S3: index<br/>private, encrypted, versioned)]
    L --> B[Bedrock: Claude<br/>answer + verify]
    L --> D[Query embeddings<br/>Databricks GTE or Titan]
    SM[Secrets Manager] -.-> L
    GH[GitHub Actions] -->|OIDC role, no keys| E[(ECR)] --> L
```

Everything is in [`deploy/terraform`](deploy/terraform), and every service is **pay-per-request**: nothing bills
while idle except S3 storage for the index (tens of MB) and the ECR image.

- **API Gateway (REST)** requires an API key and applies a usage plan (2 requests/s, burst 5, 500/day by default).
- **Lambda** runs the same Docker image through the [Lambda Web Adapter](https://github.com/awslabs/aws-lambda-web-adapter).
  At cold start it copies the index from S3 to `/tmp`. Reserved concurrency (5) caps parallel runs, and with them spend.
- **IAM** follows least privilege: the function may read only its index prefix, its one secret and its log group, and
  call Bedrock. The GitHub deploy role can be assumed only by workflow runs on `main` of this repository, and may
  only push to this ECR repository and update this one function.
- **S3** is private (all public access blocked, bucket-owner ACLs), encrypted, versioned, and refuses non-TLS
  requests. **ECR** scans images on push and keeps tags immutable.
- **Secrets** (the Databricks token for query embeddings) are set outside Terraform, so they never enter its state.
- **Monitoring:** X-Ray tracing on API Gateway and Lambda, logs with 14-day retention, and, with `alert_email`,
  alarms on Lambda errors and 5XX responses plus a monthly budget alert.

```powershell
aws login                                                       # or any AWS credentials
.\scripts\deploy.ps1 -IndexDir index-contextual -DatabricksHost https://<workspace>.cloud.databricks.com
.\scripts\destroy.ps1                                            # removes all of it
```

**Not deployed yet.** The Terraform passes `terraform validate` and CI runs it, but no `apply` has been run against
a real account.

## Limitations

- **The evaluation questions are LLM-generated** (60, one per page) and the judge is an LLM. The verifier and judge
  are the same model (GPT-OSS-120B), which may share blind spots. The 12-claim manual audit is a sanity check, not a
  measurement.
- **Retrieval hit rates on the handbook use one "correct" passage per question**, though some answers appear on more
  than one page. "Source page in top 5" is 98% for hybrid + rerank.
- **The Docker image is built in CI, not run end to end against a live index there.** The AWS stack has not been
  applied to a real account yet.
- **Bedrock IAM is broad for Claude:** `bedrock-mantle:CreateInference` is granted on `*` until the account's model
  ARNs are confirmed; narrow it then.
- **Cold starts:** the first request after idle loads torch, the reranker and the index (several seconds), and
  API Gateway REST APIs time out at 29 s.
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
  contextualize.py  Contextual Retrieval: Claude (API or Bedrock), prompt caching, on-disk context cache
  llm.py          LLM gateway client, Bedrock client     index.py    build / load an index
  api.py          FastAPI: /search, /ask, /healthz, API-key auth    aws.py   S3 index download, secrets
  evaluation.py   retrieval metrics (hit@k, MRR, failure@20)
eval/             SciFact benchmark, question generation, handbook + contextual retrieval evaluations
scripts/          download data, build index, charts, Qdrant loader, deploy.ps1 / destroy.ps1
deploy/terraform  S3, ECR, Lambda, API Gateway, IAM, GitHub OIDC, alarms, budget
.github/workflows ci (lint, tests, terraform validate, docker build) and deploy (manual, OIDC)
results/          evaluation outputs and charts
tests/            50 tests
```
