"""Embedding models behind one interface, with an on-disk cache so the corpus is only ever paid for once.

- DatabricksEmbedder: Databricks Foundation Model APIs (default `databricks-gte-large-en`, 1024-d). Requests are
  packed up to a token budget and paced to the workspace's rate limit, with retry on 429/5xx.
- BedrockEmbedder: Amazon Titan Text Embeddings V2 on Bedrock (1024-d), signed with the AWS credential chain, so a
  deployment on AWS needs no third-party token.
- OllamaEmbedder: a local model (default `nomic-embed-text`, 768-d), no network or cost.
- HashEmbedder: deterministic test double.
"""
from __future__ import annotations

import hashlib
import logging
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Callable, Protocol

import httpx
import numpy as np


log = logging.getLogger("rag.embeddings")


class EmbeddingUnavailable(RuntimeError):
    """The embedding service can't be used right now (as opposed to rejecting one particular text)."""


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


def normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


class EmbeddingCache:
    """SQLite map (model, sha256(text)) -> float32 vector. Thread-safe."""

    def __init__(self, path: Path | str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS emb (model TEXT, key TEXT, vec BLOB, PRIMARY KEY (model, key))")
        self._lock = threading.Lock()

    @staticmethod
    def key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def get_many(self, model: str, texts: list[str]) -> dict[str, np.ndarray]:
        keys = list({self.key(t) for t in texts})
        found: dict[str, np.ndarray] = {}
        with self._lock:
            for i in range(0, len(keys), 500):
                part = keys[i:i + 500]
                q = f"SELECT key, vec FROM emb WHERE model=? AND key IN ({','.join('?' * len(part))})"
                for k, blob in self._db.execute(q, [model, *part]):
                    found[k] = np.frombuffer(blob, dtype=np.float32)
        return found

    def put_many(self, model: str, items: list[tuple[str, np.ndarray]]) -> None:
        with self._lock:
            self._db.executemany("INSERT OR REPLACE INTO emb VALUES (?, ?, ?)",
                                 [(model, self.key(t), np.asarray(v, dtype=np.float32).tobytes()) for t, v in items])
            self._db.commit()


class _CachedEmbedder:
    """Base: subclasses implement _embed_batch(list[str]) -> array and _batches(list[str]).

    Building an index and answering a user need opposite things from a struggling service: a build should wait and
    retry for as long as it takes, a user should get keyword results now. So queries go through _embed_live, which
    must fail within seconds, and after a failure nobody else waits for the service until `cooldown_s` has passed."""
    name = "base"
    dim = 0
    doc_prefix = ""
    query_prefix = ""

    def __init__(self, cache: EmbeddingCache | None = None, progress: Callable[[int, int], None] | None = None):
        self.cache = cache
        self.progress = progress
        self.calls = 0
        self.tokens = 0
        self.cooldown_s = float(os.environ.get("RAG_EMBED_COOLDOWN_S", 15))
        self._down_until = 0.0

    def _embed_live(self, text: str) -> np.ndarray:
        return self._embed_batch([text])[0]

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    def _batches(self, texts: list[str]) -> list[list[str]]:
        return [texts[i:i + 64] for i in range(0, len(texts), 64)]

    def _embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        cached = self.cache.get_many(self.name, texts) if self.cache else {}
        missing = list(dict.fromkeys(t for t in texts if EmbeddingCache.key(t) not in cached))
        done = 0
        for batch in self._batches(missing):
            vecs = normalize(self._embed_batch(batch))
            if self.cache:
                self.cache.put_many(self.name, list(zip(batch, vecs)))
            cached.update({EmbeddingCache.key(t): v for t, v in zip(batch, vecs)})
            done += len(batch)
            if self.progress:
                self.progress(done, len(missing))
        return np.stack([cached[EmbeddingCache.key(t)] for t in texts])

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed([self.doc_prefix + t for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        text = self.query_prefix + text
        cached = self.cache.get_many(self.name, [text]) if self.cache else {}
        if cached:
            return next(iter(cached.values()))
        if time.monotonic() < self._down_until:
            raise EmbeddingUnavailable(f"{self.name} failed moments ago; not asking again yet")
        try:
            vec = normalize(self._embed_live(text))
        except (EmbeddingUnavailable, httpx.TransportError) as e:
            self._down_until = time.monotonic() + self.cooldown_s
            raise EmbeddingUnavailable(f"{self.name}: {e}") from e
        if self.cache:
            self.cache.put_many(self.name, [(text, vec)])
        return vec

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        return self._embed([self.query_prefix + t for t in texts])


class DatabricksEmbedder(_CachedEmbedder):
    dim = 1024

    def __init__(self, endpoint: str = "databricks-gte-large-en", profile: str | None = None,
                 max_tokens_per_request: int = 2000, max_chars_per_text: int = 2000, min_interval_s: float = 1.05,
                 max_tokens_per_minute: int = 60_000, max_texts_per_request: int = 10, max_retries: int = 30, **kw):
        super().__init__(**kw)
        from databricks.sdk.core import Config

        self.cfg = Config(profile=profile) if profile else Config()
        self.endpoint = endpoint
        self.name = f"databricks/{endpoint}"
        self.url = f"{self.cfg.host}/serving-endpoints/{endpoint}/invocations"
        self.max_tokens_per_request = max_tokens_per_request
        self.max_chars = max_chars_per_text  # GTE reads at most 512 tokens; longer text is truncated anyway
        self.min_interval_s = min_interval_s
        self.max_retries = max_retries
        self.max_tokens_per_minute = max_tokens_per_minute
        self.max_texts = max_texts_per_request  # the workspace QPS limit counts each input text
        self._sent: list[tuple[float, int]] = []  # (time, estimated tokens) of requests in the last minute
        self._last = 0.0
        self._http = httpx.Client(timeout=120)

    def _batches(self, texts: list[str]) -> list[list[str]]:
        out, cur, budget = [], [], 0
        for t in texts:
            cost = min(len(t), self.max_chars) // 4 + 8
            if cur and (budget + cost > self.max_tokens_per_request or len(cur) >= self.max_texts):
                out.append(cur)
                cur, budget = [], 0
            cur.append(t)
            budget += cost
        if cur:
            out.append(cur)
        return out

    def _pace(self, cost: int) -> None:
        """Stay under both the workspace's requests-per-second and tokens-per-minute limits."""
        while True:
            now = time.monotonic()
            self._sent = [(t, c) for t, c in self._sent if now - t < 60]
            wait = self.min_interval_s - (now - self._last)
            if sum(c for _, c in self._sent) + cost > self.max_tokens_per_minute and self._sent:
                wait = max(wait, 60 - (now - self._sent[0][0]))
            if wait <= 0:
                break
            time.sleep(wait)
        self._last = time.monotonic()
        self._sent.append((self._last, cost))

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        payload = {"input": [t[:self.max_chars] for t in texts]}
        cost = sum(len(t) // 4 + 8 for t in payload["input"])
        for attempt in range(self.max_retries + 1):
            self._pace(cost)
            try:
                r = self._http.post(self.url, headers=self.cfg.authenticate(), json=payload)
            except httpx.TransportError as e:
                if attempt == self.max_retries:
                    raise
                log.warning("transport error %r, retry %d", e, attempt + 1)
                time.sleep(2 ** min(attempt, 5))
                continue
            if r.status_code == 200:
                d = r.json()
                self.calls += 1
                self.tokens += d.get("usage", {}).get("prompt_tokens", 0)
                return np.array([row["embedding"] for row in sorted(d["data"], key=lambda x: x["index"])])
            if r.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                delay = min(float(r.headers.get("retry-after") or 2 ** attempt), 60)
                log.warning("HTTP %s from %s (batch of %d, ~%d tokens), retry %d in %.0f s",
                            r.status_code, self.endpoint, len(texts), cost, attempt + 1, delay)
                time.sleep(delay)
                continue
            raise RuntimeError(f"Databricks embeddings HTTP {r.status_code}: {r.text[:300]}")
        raise RuntimeError("unreachable")

    def _embed_live(self, text: str) -> np.ndarray:
        """One user is waiting: no pacing, short timeout, one quick retry."""
        for attempt in (0, 1):
            r = self._http.post(self.url, headers=self.cfg.authenticate(), json={"input": [text[:self.max_chars]]},
                                timeout=5)
            if r.status_code == 200:
                d = r.json()
                self.calls += 1
                self.tokens += d.get("usage", {}).get("prompt_tokens", 0)
                return np.array(d["data"][0]["embedding"])
            if r.status_code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"Databricks embeddings HTTP {r.status_code}: {r.text[:300]}")
            if attempt == 0:
                time.sleep(0.5)
        if r.status_code == 429:  # busy, not down: this search goes without, the next one may get through
            raise RuntimeError("Databricks embeddings: rate limited")
        raise EmbeddingUnavailable(f"HTTP {r.status_code}")


class BedrockEmbedder(_CachedEmbedder):
    def __init__(self, model: str = "amazon.titan-embed-text-v2:0", dim: int = 1024, region: str | None = None,
                 client=None, max_chars_per_text: int = 20000, **kw):
        super().__init__(**kw)
        if client is None:
            import boto3

            from botocore.config import Config

            client = boto3.client("bedrock-runtime", region_name=region, config=Config(
                connect_timeout=3, read_timeout=10))
        self.client, self.model, self.dim, self.max_chars = client, model, dim, max_chars_per_text
        self.name = f"bedrock/{model}"

    def _batches(self, texts: list[str]) -> list[list[str]]:
        return [texts[i:i + 16] for i in range(0, len(texts), 16)]

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        import json

        out = []
        for t in texts:  # Titan V2 takes one text per request
            r = self.client.invoke_model(modelId=self.model, contentType="application/json", accept="application/json",
                                         body=json.dumps({"inputText": t[:self.max_chars], "dimensions": self.dim,
                                                          "normalize": True}))
            d = json.loads(r["body"].read())
            self.calls += 1
            self.tokens += d.get("inputTextTokenCount", 0)
            out.append(d["embedding"])
        return np.array(out)

    def _embed_live(self, text: str) -> np.ndarray:
        from botocore.exceptions import BotoCoreError, ClientError

        try:
            return self._embed_batch([text])[0]
        except BotoCoreError as e:
            raise EmbeddingUnavailable(str(e)) from e
        except ClientError as e:
            if e.response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0) >= 500:
                raise EmbeddingUnavailable(str(e)) from e
            raise


class OllamaEmbedder(_CachedEmbedder):
    def __init__(self, model: str = "nomic-embed-text", url: str = "http://127.0.0.1:11434", dim: int = 768, **kw):
        super().__init__(**kw)
        self.model, self.url, self.dim = model, url.rstrip("/"), dim
        self.name = f"ollama/{model}"
        if model.startswith("nomic-embed-text"):  # nomic was trained with task prefixes
            self.doc_prefix, self.query_prefix = "search_document: ", "search_query: "
        self._http = httpx.Client(timeout=600)

    def _batches(self, texts: list[str]) -> list[list[str]]:
        return [texts[i:i + 32] for i in range(0, len(texts), 32)]

    def _embed_live(self, text: str) -> np.ndarray:
        return self._embed_batch([text], timeout=30)[0]  # the first query may have to load the model

    def _embed_batch(self, texts: list[str], timeout: float = 600) -> np.ndarray:
        r = self._http.post(f"{self.url}/api/embed", json={"model": self.model, "input": texts, "truncate": True},
                            timeout=timeout)
        r.raise_for_status()
        self.calls += 1
        return np.array(r.json()["embeddings"])


class HashEmbedder(_CachedEmbedder):
    """Bag-of-words hashed into `dim` buckets: deterministic, lexical, good enough for tests."""

    def __init__(self, dim: int = 256, **kw):
        super().__init__(**kw)
        self.dim, self.name = dim, f"hash-{dim}"

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        from .text import tokenize

        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                out[i, int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
            out[i, 0] += 1e-3  # never all-zero
        return out


def make_embedder(spec: str, cache: EmbeddingCache | None = None, **kw) -> Embedder:
    """'databricks:<endpoint>' | 'bedrock:<model id>' | 'ollama:<model>' | 'hash'."""
    kind, _, arg = spec.partition(":")
    if kind == "databricks":
        return DatabricksEmbedder(arg or "databricks-gte-large-en", cache=cache, **kw)
    if kind == "bedrock":
        return BedrockEmbedder(arg or "amazon.titan-embed-text-v2:0", cache=cache, **kw)
    if kind == "ollama":
        return OllamaEmbedder(arg or "nomic-embed-text", cache=cache, **kw)
    if kind == "hash":
        return HashEmbedder(cache=cache)
    raise ValueError(f"unknown embedder {spec!r}")
