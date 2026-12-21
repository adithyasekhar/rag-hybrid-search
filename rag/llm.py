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


class BedrockClient:
    """The same chat(route, ...) interface as GatewayClient, served by Claude on Amazon Bedrock directly (official
    Anthropic SDK, `AnthropicBedrockMantle`, AWS credential chain). Lets the API run on AWS without the gateway.

    Routes map to Bedrock model ids; override with RAG_BEDROCK_ROUTES="smart=anthropic.claude-opus-5-5,...".
    Current Claude models always think and reject `temperature`, so `temperature` is ignored and `max_tokens` is
    raised to a floor that leaves room for thinking before the answer."""

    DEFAULT_ROUTES = {"smart": "anthropic.claude-opus-5-5", "open-weights": "anthropic.claude-opus-5-5"}

    def __init__(self, routes: dict[str, str] | None = None, region: str | None = None, client=None,
                 effort: str | None = None, min_max_tokens: int = 8000):
        if client is None:
            from anthropic import AnthropicBedrockMantle

            region = region or os.environ.get("RAG_BEDROCK_REGION") or None
            client = AnthropicBedrockMantle(aws_region=region) if region else AnthropicBedrockMantle()
        env = os.environ.get("RAG_BEDROCK_ROUTES", "")
        parsed = dict(p.split("=", 1) for p in env.split(",") if "=" in p)
        self.routes = {**self.DEFAULT_ROUTES, **(routes or {}), **parsed}
        self.client, self.min_max_tokens = client, min_max_tokens
        self.effort = effort or os.environ.get("RAG_BEDROCK_EFFORT") or None

    def chat(self, route: str, messages: list[dict], max_tokens: int = 512, temperature: float | None = None) -> LLMReply:
        from .contextualize import Usage, price_of

        model = self.routes.get(route, route)
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        turns = [m for m in messages if m["role"] != "system"]
        kw: dict = {"system": system} if system else {}
        if self.effort:
            kw["output_config"] = {"effort": self.effort}
        try:
            msg = self.client.messages.create(model=model, max_tokens=max(max_tokens, self.min_max_tokens),
                                              messages=turns, **kw)
        except Exception as e:  # anthropic.APIError and transport errors: same contract as the gateway client
            raise LLMError(f"bedrock {model}: {e}") from e
        if msg.stop_reason == "refusal":
            raise LLMError(f"bedrock {model}: request declined (refusal)")
        u = msg.usage
        usage = Usage(input_tokens=u.input_tokens or 0, output_tokens=u.output_tokens or 0,
                      cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
                      cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0)
        return LLMReply(text="".join(b.text for b in msg.content if b.type == "text"), served_by=f"bedrock/{model}",
                        cost_usd=price_of(model, usage), input_tokens=usage.input_tokens,
                        output_tokens=usage.output_tokens)
