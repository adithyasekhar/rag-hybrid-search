"""Client for the LLM gateway (github.com/adithyasekhar/llm-gateway): every model call in this project goes through
it, so it inherits the gateway's provider fallback, per-team budget, rate limits and cost tracking."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import httpx


@dataclass
class LLMReply:
    text: str
    served_by: str = ""
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    fell_back: bool = False
    attempts: list = field(default_factory=list)


class LLMError(RuntimeError):
    pass


class GatewayClient:
    def __init__(self, url: str | None = None, api_key: str | None = None, timeout_s: float = 240,
                 transport: httpx.BaseTransport | None = None):
        self.url = (url or os.environ.get("GATEWAY_URL", "http://127.0.0.1:8080")).rstrip("/")
        key = api_key or os.environ.get("GATEWAY_API_KEY", "")
        self._http = httpx.Client(base_url=self.url, timeout=timeout_s, transport=transport,
                                  headers={"Authorization": f"Bearer {key}"})

    def chat(self, route: str, messages: list[dict], max_tokens: int = 512, temperature: float | None = None) -> LLMReply:
        body: dict = {"model": route, "messages": messages, "max_tokens": max_tokens}
        if temperature is not None:
            body["temperature"] = temperature
        try:
            r = self._http.post("/v1/chat/completions", json=body)
        except httpx.TransportError as e:
            raise LLMError(f"gateway unreachable at {self.url}: {e}") from e
        if r.status_code != 200:
            try:
                err = r.json()["error"]
                msg = f"{err.get('code')}: {err.get('message')}"
            except Exception:
                msg = r.text[:300]
            raise LLMError(f"gateway HTTP {r.status_code} {msg}")
        d = r.json()
        g = d.get("x_gateway", {})
        u = d.get("usage", {})
        return LLMReply(text=d["choices"][0]["message"]["content"] or "", served_by=g.get("served_by", ""),
                        cost_usd=float(g.get("cost_usd") or 0.0), input_tokens=u.get("prompt_tokens", 0),
                        output_tokens=u.get("completion_tokens", 0), fell_back=bool(g.get("fell_back")),
                        attempts=g.get("attempts", []))
