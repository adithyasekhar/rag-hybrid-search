"""Contextual Retrieval (Anthropic, Sept 2024): before indexing, an LLM writes a short context for every chunk that
situates it within its whole page ("This section of the Travel page covers receipts for local taxi trips..."). The
context is prepended to the chunk for both the embedding and the BM25 index, so a fragment like "submit it within
5 days" becomes findable by what it is about.

Cost control:
- Prompt caching: the whole page is sent first and marked cacheable, and all chunks of a page are processed one after
  another, so every call after the first reads the page from the cache (about a tenth of the input price).
- An on-disk cache keyed by (model, page, chunk) means re-indexing only pays for chunks or pages that changed.

Model calls go through the official Anthropic SDK. A Bedrock model ID (`anthropic.claude-...`) uses the Bedrock
client (`AnthropicBedrockMantle`), signed with the normal AWS credential chain; a plain ID (`claude-...`) uses the
Claude API, with credentials from `ant auth login` or ANTHROPIC_API_KEY. Neither stores a key in this repo.
"""
from __future__ import annotations

import hashlib
import logging
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

log = logging.getLogger("rag.contextualize")

INSTRUCTION = """Here is a chunk from the document above:
<chunk>
{chunk}
</chunk>
Write a short, succinct context (one or two sentences) that situates this chunk within the overall document, to improve
search retrieval of the chunk. Name the topic and anything the chunk refers to but does not name. Answer only with the
context and nothing else."""

# USD per million tokens: (input, output, cache write, cache read). Claude API list prices; Amazon Bedrock bills
# separately (regional endpoints add 10%), so treat Bedrock costs computed from this table as estimates.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00, 5.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 2.50, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.125, 0.01),
}


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0
    refusals: int = 0
    cost_usd: float = 0.0

    def add(self, other: "Usage") -> None:
        for k in self.__dataclass_fields__:
            setattr(self, k, getattr(self, k) + getattr(other, k))

    def to_dict(self) -> dict:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__}
        d["cost_usd"] = round(self.cost_usd, 4)
        return d


def price_of(model: str, u: Usage) -> float:
    base = model.removeprefix("anthropic.").removeprefix("us.").removeprefix("global.")
    p = PRICES.get(base)
    if not p:
        return 0.0
    return (u.input_tokens * p[0] + u.output_tokens * p[1] + u.cache_write_tokens * p[2]
            + u.cache_read_tokens * p[3]) / 1e6


class Contextualizer(Protocol):
    name: str

    def context(self, document: str, chunk: str) -> tuple[str, Usage]: ...


BEDROCK_PREFIXES = ("anthropic.", "us.", "global.")


def is_bedrock_model(model: str) -> bool:
    return model.startswith(BEDROCK_PREFIXES)


class ClaudeContextualizer:
    """Claude on Amazon Bedrock (`anthropic.claude-...` IDs) or the Claude API (`claude-...` IDs)."""

    def __init__(self, model: str = "anthropic.claude-opus-5-5", region: str | None = None, client=None,
                 effort: str | None = "low", max_tokens: int = 2000):
        if client is None:
            if is_bedrock_model(model):
                from anthropic import AnthropicBedrockMantle

                kw = {"aws_region": region} if region else {}
                client = AnthropicBedrockMantle(max_retries=6, **kw)
            else:
                from anthropic import Anthropic

                client = Anthropic(max_retries=6)  # ant auth login profile, or ANTHROPIC_API_KEY
        self.client, self.model, self.effort, self.max_tokens = client, model, effort, max_tokens
        self.provider = "bedrock" if is_bedrock_model(model) else "claude-api"
        self.name = f"claude/{model}"

    def context(self, document: str, chunk: str) -> tuple[str, Usage]:
        kw = {"output_config": {"effort": self.effort}} if self.effort else {}
        msg = self.client.messages.create(
            model=self.model, max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": [
                # Stable prefix first, marked cacheable: every later chunk of this page reads it from the cache.
                {"type": "text", "text": f"<document>\n{document}\n</document>", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": INSTRUCTION.format(chunk=chunk)},
            ]}], **kw)
        u = msg.usage
        usage = Usage(calls=1, input_tokens=u.input_tokens or 0, output_tokens=u.output_tokens or 0,
                      cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
                      cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0)
        usage.cost_usd = price_of(self.model, usage)
        if msg.stop_reason == "refusal":
            usage.refusals = 1
            return "", usage  # the chunk is still indexed, just without a context
        text = " ".join(b.text for b in msg.content if b.type == "text").strip()
        return " ".join(text.split()), usage


class FakeContextualizer:
    """Test double: the context names the page's first line (its title)."""
    name = "fake"

    def __init__(self):
        self.calls = 0

    def context(self, document: str, chunk: str) -> tuple[str, Usage]:
        self.calls += 1
        title = document.splitlines()[0].lstrip("# ").strip()
        return f"From the {title} page.", Usage(calls=1)


class ContextCache:
    """SQLite map (contextualizer, sha256(page), sha256(chunk)) -> context. Thread-safe."""

    def __init__(self, path: Path | str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS ctx (model TEXT, doc TEXT, chunk TEXT, context TEXT, "
                         "PRIMARY KEY (model, doc, chunk))")
        self._lock = threading.Lock()

    @staticmethod
    def _h(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def get(self, model: str, doc: str, chunk: str) -> str | None:
        with self._lock:
            row = self._db.execute("SELECT context FROM ctx WHERE model=? AND doc=? AND chunk=?",
                                   (model, self._h(doc), self._h(chunk))).fetchone()
        return row[0] if row else None

    def put(self, model: str, doc: str, chunk: str, context: str) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO ctx VALUES (?, ?, ?, ?)",
                             (model, self._h(doc), self._h(chunk), context))
            self._db.commit()


@dataclass
class ContextReport:
    contextualizer: str
    chunks: int = 0
    from_cache: int = 0
    failed: int = 0
    usage: Usage = field(default_factory=Usage)

    def to_dict(self) -> dict:
        return {"contextualizer": self.contextualizer, "chunks": self.chunks, "from_cache": self.from_cache,
                "failed": self.failed, "usage": self.usage.to_dict()}


def contextualize_chunks(chunks: list, pages: dict[str, str], ctx: Contextualizer, cache: ContextCache | None = None,
                         workers: int = 8, progress: Callable[[int, int], None] | None = None) -> ContextReport:
    """Set chunk.context for every chunk, in place. Pages run in parallel; the chunks of one page run in order, so the
    first call writes the page to the prompt cache and the rest read it."""
    report = ContextReport(contextualizer=ctx.name, chunks=len(chunks))
    by_doc: dict[str, list] = {}
    for c in chunks:
        by_doc.setdefault(c.doc, []).append(c)
    lock = threading.Lock()
    done = [0]

    def run_page(doc: str, page_chunks: list) -> None:
        page = pages[doc]
        for c in page_chunks:
            hit = cache.get(ctx.name, page, c.text) if cache else None
            if hit is not None:
                c.context = hit
                with lock:
                    report.from_cache += 1
            else:
                try:
                    c.context, u = ctx.context(page, c.text)
                except Exception as e:  # one bad call must not sink a 2,000-chunk build
                    log.warning("context failed for %s: %r", c.id, e)
                    c.context, u = "", None
                    with lock:
                        report.failed += 1
                if u is not None:
                    with lock:
                        report.usage.add(u)
                    if cache:
                        cache.put(ctx.name, page, c.text, c.context)
            with lock:
                done[0] += 1
                if progress:
                    progress(done[0], len(chunks))

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for f in as_completed([pool.submit(run_page, d, cs) for d, cs in by_doc.items()]):
            f.result()
    return report
