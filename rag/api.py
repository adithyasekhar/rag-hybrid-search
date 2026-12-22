"""HTTP API.  uvicorn --factory rag.api:create_app --port 8000

Environment:
  Index      RAG_INDEX_DIR (default index/), RAG_INDEX_S3_URI (optional: download the index from S3 at startup),
             QDRANT_URL (optional Qdrant server instead of the embedded store)
  Models     RAG_EMBEDDER (databricks:databricks-gte-large-en | bedrock:amazon.titan-embed-text-v2:0),
             DATABRICKS_CONFIG_PROFILE or DATABRICKS_HOST + DATABRICKS_TOKEN (or DATABRICKS_TOKEN_SECRET_ARN),
             RAG_RERANKER (Hugging Face id / local path, or bedrock:cohere.rerank-v3-5:0),
             RAG_LLM (gateway | bedrock), GATEWAY_URL, GATEWAY_API_KEY, RAG_BEDROCK_ROUTES, RAG_BEDROCK_REGION,
             RAG_ANSWER_ROUTE (smart), RAG_VERIFY_ROUTE (open-weights), RAG_MIN_RERANK_SCORE
  Auth       RAG_AUTH = keys (default) | api_gateway | off
               keys:        /search and /ask need an API key (x-api-key header or Authorization: Bearer) from
                            RAG_API_KEYS (comma-separated) or RAG_API_KEYS_SECRET_ARN; the app refuses to start
                            without one.
               api_gateway: keys are checked by the Amazon API Gateway usage plan in front of the app
                            (deploy/terraform), which is the only way to reach it.
               off:         local development only.
"""
from __future__ import annotations

import hashlib
import hmac
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from .answer import Answerer
from .retriever import MODES, SearchUnavailable

log = logging.getLogger("rag.api")
AUTH_MODES = ("keys", "api_gateway", "off")


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(5, ge=1, le=50)
    mode: str = "hybrid_rerank"


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    k: int = Field(6, ge=1, le=20)


def _digest(key: str) -> bytes:
    return hashlib.sha256(key.encode("utf-8")).digest()


def _configured_keys() -> list[str]:
    from .aws import parse_keys, read_secret

    if os.environ.get("RAG_API_KEYS"):
        return parse_keys(os.environ["RAG_API_KEYS"])
    if os.environ.get("RAG_API_KEYS_SECRET_ARN"):
        return parse_keys(read_secret(os.environ["RAG_API_KEYS_SECRET_ARN"]))
    return []


def _default_components():
    from .embeddings import EmbeddingCache, make_embedder
    from .index import load_index
    from .rerank import make_reranker

    index_dir = Path(os.environ.get("RAG_INDEX_DIR", "index"))
    if os.environ.get("RAG_INDEX_S3_URI") and not (index_dir / "manifest.json").exists():
        from .aws import download_prefix

        download_prefix(os.environ["RAG_INDEX_S3_URI"], index_dir)
    spec = os.environ.get("RAG_EMBEDDER", "databricks:databricks-gte-large-en")
    kw = {}
    if spec.startswith("databricks"):
        if os.environ.get("DATABRICKS_TOKEN_SECRET_ARN") and not os.environ.get("DATABRICKS_TOKEN"):
            from .aws import read_secret

            os.environ["DATABRICKS_TOKEN"] = read_secret(os.environ["DATABRICKS_TOKEN_SECRET_ARN"])
        if os.environ.get("DATABRICKS_CONFIG_PROFILE"):
            kw["profile"] = os.environ["DATABRICKS_CONFIG_PROFILE"]
    embedder = make_embedder(spec, cache=EmbeddingCache(index_dir / "query_cache.sqlite"), **kw)
    reranker = make_reranker(os.environ.get("RAG_RERANKER", "cross-encoder/ms-marco-MiniLM-L6-v2"))
    index = load_index(index_dir, embedder, reranker, qdrant_url=os.environ.get("QDRANT_URL") or None)
    if os.environ.get("RAG_LLM", "gateway") == "bedrock":
        from .llm import BedrockClient

        return index, BedrockClient()
    from .llm import GatewayClient

    return index, GatewayClient()


def create_app(index=None, llm=None, api_keys: list[str] | None = None, auth: str | None = None) -> FastAPI:
    auth = auth or os.environ.get("RAG_AUTH", "keys")
    if auth not in AUTH_MODES:
        raise ValueError(f"RAG_AUTH must be one of {AUTH_MODES}, not {auth!r}")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if auth == "keys":
            keys = api_keys if api_keys is not None else _configured_keys()
            if not keys:
                raise RuntimeError("RAG_AUTH=keys but no API keys are configured: set RAG_API_KEYS or "
                                   "RAG_API_KEYS_SECRET_ARN (or RAG_AUTH=off for local development)")
            app.state.key_digests = [_digest(k) for k in keys]
        elif auth == "off":
            log.warning("RAG_AUTH=off: /search and /ask are open to anyone who can reach this port")
        idx, client = (index, llm) if index is not None else _default_components()
        idx.retriever.fall_back = True
        app.state.index = idx
        app.state.answerer = Answerer(
            idx, client, answer_route=os.environ.get("RAG_ANSWER_ROUTE", "smart"),
            verify_route=os.environ.get("RAG_VERIFY_ROUTE", "open-weights"),
            min_rerank_score=float(os.environ.get("RAG_MIN_RERANK_SCORE", "-4.0")))
        yield
        if index is None:
            idx.close()

    app = FastAPI(title="Handbook RAG", version="1.1.0", lifespan=lifespan)

    def require_key(request: Request) -> None:
        if auth != "keys":
            return
        given = request.headers.get("x-api-key", "")
        bearer = request.headers.get("authorization", "")
        if not given and bearer.lower().startswith("bearer "):
            given = bearer[7:].strip()
        d = _digest(given)
        # Compare against every key without stopping early, so timing does not reveal which (if any) matched.
        ok = False
        for kd in app.state.key_digests:
            ok |= hmac.compare_digest(d, kd)
        if not given or not ok:
            raise HTTPException(401, "missing or invalid API key", headers={"WWW-Authenticate": "Bearer"})

    @app.get("/healthz")
    def healthz():
        m = app.state.index.manifest
        return {"status": "ok", "chunks": m["chunks"], "documents": m["documents"], "embedder": m["embedder"],
                "contextual": bool(m.get("contextual_retrieval"))}

    @app.post("/search", dependencies=[Depends(require_key)])
    def search(req: SearchRequest):
        if req.mode not in MODES:
            raise HTTPException(400, f"mode must be one of {list(MODES)}")
        idx = app.state.index
        try:
            res = idx.retriever.search(req.query, k=req.k, mode=req.mode)
        except SearchUnavailable as e:
            raise HTTPException(503, f"{e}; a hybrid or bm25 mode still works", headers={"Retry-After": "15"}) from e
        return {"query": req.query, "mode": req.mode, "timings_ms": res.timings_ms, "degraded": res.degraded, "hits": [
            {"rank": r, "chunk_id": idx.chunks[h.idx].id, "title": idx.chunks[h.idx].title,
             "section": idx.chunks[h.idx].section, "url": idx.chunks[h.idx].url, "score": round(h.score, 4),
             "retriever_ranks": h.ranks, "context": idx.chunks[h.idx].context, "text": idx.chunks[h.idx].text}
            for r, h in enumerate(res.hits, start=1)]}

    @app.post("/ask", dependencies=[Depends(require_key)])
    def ask(req: AskRequest):
        return app.state.answerer.ask(req.question, k=req.k).to_dict()

    return app
