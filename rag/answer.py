"""Grounded answers with checked citations.

1. Retrieve passages (hybrid + rerank). If even the best passage scores below a relevance threshold, decline
   without calling an LLM at all.
2. Generate: the model may use only the numbered sources and must cite one after every sentence, or reply
   NOT_IN_SOURCES.
3. Verify: a second model call checks every sentence against exactly the sources it cites. Sentences that are
   uncited, cite a source that doesn't exist, or aren't supported by their sources are flagged, and removed from
   the final answer. If nothing survives, the system declines.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field

from .llm import GatewayClient, LLMError

NOT_FOUND = "NOT_IN_SOURCES"

ANSWER_SYSTEM = f"""You answer questions about an organization's handbook using ONLY the numbered sources provided.

Rules:
- End every sentence with the number of each source that supports it, like [2] or [1][3].
- State only what the sources say. No outside knowledge, no guesses.
- If the sources do not answer the question, reply with exactly {NOT_FOUND} and nothing else.
- Answer in at most 5 sentences of plain prose (no headings, no lists).

Example of the required format:
Submit receipts within five days of returning [2]. Late receipts need your supervisor's approval [2][4]."""

VERIFY_SYSTEM = """You check whether claims are supported by numbered source passages.
- A claim that cites sources is judged ONLY against the sources it cites.
- A claim marked "cites none" is judged against all the sources; if some support it, list them in "sources".
A claim is supported only if the passages state it or directly imply it. Information missing from the passages means
NOT supported, even if it is true. Paraphrase is fine.
Reply with a JSON array only, one object per claim, in order:
[{"claim": 1, "supported": true, "sources": [2], "reason": "<10 words>"}, ...]"""

_CITE_GROUP = r"(?:\s*\[\d+(?:\s*,\s*\d+)*\])+"
_CITES = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


@dataclass
class Sentence:
    text: str                     # without citation markers
    citations: list[int]
    status: str = "unchecked"     # supported | unsupported | uncited | bad_citation | unchecked
    reason: str = ""
    repaired: bool = False        # citation was missing; the verifier found the supporting source


@dataclass
class Source:
    n: int
    chunk_id: str
    title: str
    section: str
    url: str
    rerank_score: float | None
    text: str


@dataclass
class Answer:
    question: str
    status: str                       # answered | declined
    answer: str                       # final, verified answer (or the decline message)
    decline_reason: str = ""          # low_relevance | model_declined | nothing_verified | error
    degraded: list[str] = field(default_factory=list)  # search stages that were down: "dense", "rerank"
    draft: str = ""                   # model output before verification
    sentences: list[Sentence] = field(default_factory=list)
    sources: list[Source] = field(default_factory=list)
    support_rate: float | None = None  # verified-supported sentences / sentences in draft
    served_by: dict = field(default_factory=dict)
    cost_usd: float = 0.0
    timings_ms: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def split_sentences(text: str) -> list[Sentence]:
    """Split an answer into sentences, attaching each run of [n] markers to the sentence it follows."""
    text = re.sub(r"([.!?])(" + _CITE_GROUP + r")", r"\2\1", text.strip())  # "x. [2]" -> "x [2]."
    out = []
    for line in re.split(r"\n+", text):
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line).strip()
        for part in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])", line):
            part = part.strip()
            if not part or not re.search(r"[A-Za-z0-9]", _CITES.sub("", part)):
                continue
            cites = [int(n) for g in _CITES.findall(part) for n in re.split(r"\s*,\s*", g)]
            claim = re.sub(r"\s+([.!?,;:])", r"\1", _CITES.sub("", part)).strip()
            out.append(Sentence(text=claim, citations=list(dict.fromkeys(cites))))
    return out


def parse_verdicts(text: str, n: int) -> list[tuple[bool, str, list[int]]]:
    """Read the verifier's JSON array: (supported, reason, sources) per claim. Missing or unreadable = not supported."""
    verdicts: list[tuple[bool, str, list[int]]] = [(False, "verifier gave no verdict", [])] * n
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return verdicts
    try:
        items = json.loads(m.group(0))
    except json.JSONDecodeError:
        return verdicts
    for pos, item in enumerate(items if isinstance(items, list) else []):
        if not isinstance(item, dict):
            continue
        idx = item.get("claim", pos + 1)
        try:
            idx = int(idx) - 1
        except (TypeError, ValueError):
            continue
        if 0 <= idx < n:
            sup = item.get("supported")
            src = item.get("sources") or []
            src = [int(x) for x in (src if isinstance(src, list) else [src]) if str(x).strip().isdigit()]
            verdicts[idx] = (sup is True or str(sup).lower() == "true", str(item.get("reason", ""))[:200], src)
    return verdicts


def format_sources(sources: list[Source]) -> str:
    parts = []
    for s in sources:
        where = s.title + (f" > {s.section}" if s.section else "")
        parts.append(f"[{s.n}] ({where})\n{s.text}")
    return "\n\n".join(parts)


class Answerer:
    def __init__(self, index, llm: GatewayClient, answer_route: str = "smart", verify_route: str = "open-weights",
                 k: int = 6, min_rerank_score: float = -4.0, verify: bool = True):
        self.index, self.llm = index, llm
        self.answer_route, self.verify_route = answer_route, verify_route
        self.k, self.min_rerank_score, self.verify = k, min_rerank_score, verify

    def ask(self, question: str, k: int | None = None) -> Answer:
        t: dict[str, float] = {}
        t0 = time.perf_counter()
        res = self.index.retriever.search(question, k=k or self.k, mode="hybrid_rerank")
        t.update({f"retrieve.{n}": v for n, v in res.timings_ms.items()})
        t["retrieve"] = round((time.perf_counter() - t0) * 1000, 1)
        sources = []
        for n, h in enumerate(res.hits, start=1):
            c = self.index.chunks[h.idx]
            sources.append(Source(n=n, chunk_id=c.id, title=c.title, section=c.section, url=c.url,
                                  rerank_score=None if h.rerank_score is None else round(h.rerank_score, 3),
                                  text=c.text))
        ans = Answer(question=question, status="answered", answer="", sources=sources, timings_ms=t,
                     degraded=res.degraded)

        best = max((s.rerank_score for s in sources if s.rerank_score is not None), default=None)
        if not sources or (best is not None and best < self.min_rerank_score):
            return self._decline(ans, "low_relevance")

        t0 = time.perf_counter()
        try:
            reply = self.llm.chat(self.answer_route, [
                {"role": "system", "content": ANSWER_SYSTEM},
                {"role": "user", "content": f"Sources:\n\n{format_sources(sources)}\n\nQuestion: {question}"}],
                max_tokens=400, temperature=0)
        except LLMError as e:
            ans.draft = str(e)
            return self._decline(ans, "error")
        t["generate"] = round((time.perf_counter() - t0) * 1000, 1)
        ans.served_by["answer"] = reply.served_by
        ans.cost_usd += reply.cost_usd
        ans.draft = reply.text.strip()
        if not ans.draft or NOT_FOUND in ans.draft:
            return self._decline(ans, "model_declined")

        ans.sentences = split_sentences(ans.draft)
        to_check = []
        for i, s in enumerate(ans.sentences):
            if any(c < 1 or c > len(sources) for c in s.citations):
                s.status, s.reason = "bad_citation", "cites a source that does not exist"
            else:
                to_check.append(i)  # uncited sentences too: the verifier may find their source

        if self.verify and to_check:
            t0 = time.perf_counter()
            claims = "\n".join(
                f'{j}. "{ans.sentences[i].text}" cites {ans.sentences[i].citations or "none"}'
                for j, i in enumerate(to_check, start=1))
            try:
                v = self.llm.chat(self.verify_route, [
                    {"role": "system", "content": VERIFY_SYSTEM},
                    {"role": "user", "content": f"Sources:\n\n{format_sources(sources)}\n\nClaims:\n{claims}"}],
                    max_tokens=1500, temperature=0)
                verdicts = parse_verdicts(v.text, len(to_check))
                ans.served_by["verify"] = v.served_by
                ans.cost_usd += v.cost_usd
            except LLMError as e:
                # Not the same as "unsupported": the answer may well be in the handbook, nobody could check it.
                for i in to_check:
                    ans.sentences[i].reason = f"verifier error: {e}"
                return self._decline(ans, "error")
            for i, (ok, reason, found) in zip(to_check, verdicts):
                s = ans.sentences[i]
                s.reason = reason
                if s.citations:
                    s.status = "supported" if ok else "unsupported"
                else:
                    found = [c for c in dict.fromkeys(found) if 1 <= c <= len(sources)]
                    if ok and found:
                        s.status, s.citations, s.repaired = "supported", found, True
                    else:
                        s.status = "uncited"
            t["verify"] = round((time.perf_counter() - t0) * 1000, 1)
        else:
            for i in to_check:
                s = ans.sentences[i]
                s.status, s.reason = ("unchecked", "") if s.citations else ("uncited", "no citation")

        keep = [s for s in ans.sentences if s.status in ("supported", "unchecked")]
        ans.support_rate = round(sum(s.status == "supported" for s in ans.sentences) / len(ans.sentences), 3) \
            if ans.sentences else 0.0
        if not keep:
            return self._decline(ans, "nothing_verified")
        ans.answer = " ".join(f"{s.text}" + "".join(f"[{c}]" for c in s.citations) for s in keep)
        ans.cost_usd = round(ans.cost_usd, 6)
        return ans

    @staticmethod
    def _decline(ans: Answer, reason: str) -> Answer:
        ans.status, ans.decline_reason = "declined", reason
        if reason == "error":
            ans.answer = "The answer service is unavailable right now."
        elif ans.degraded:
            ans.answer = "I couldn't find this, but part of the search is down right now. Please try again later."
        else:
            ans.answer = "I couldn't find this in the handbook."
        ans.cost_usd = round(ans.cost_usd, 6)
        return ans
