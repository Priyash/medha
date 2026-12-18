"""Talking to one served model: the reply type every caller gets, and two clients for an OpenAI-compatible endpoint.

    Proposal            one answer with its cost (tokens, seconds) and the label of the model / arm that wrote it
    LangChainProposer   any LangChain chat model (default: ChatOpenAI over our vLLM server), one .batch call per batch
    ChatServerProposer  the same endpoint with the standard library only: the fallback where LangChain is not installed
    local_vllm(...)     the ChatOpenAI for a locally served model (no key; Qwen3 thinking off unless asked)
    client_for(endpoint, temperature)   the LangChain client if LangChain is installed, else the stdlib one

A failed call is an answer that says so (recorded, never a crashed run); the gateway's failover reads that marker.
"""

from __future__ import annotations

import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

FAILED = "(request failed"


@dataclass(frozen=True)
class Proposal:
    text: str
    model: str
    tokens: int = 0
    seconds: float = 0.0


class LangChainProposer:
    def __init__(self, chat_model, name: str | None = None, max_concurrency: int = 16):
        self.model, self.max_concurrency = chat_model, max_concurrency
        self.name = name or getattr(chat_model, "model_name", None) or type(chat_model).__name__

    def propose(self, prompts: list[str]) -> list[Proposal]:
        t0 = time.monotonic()
        msgs = self.model.batch(prompts, config={"max_concurrency": self.max_concurrency}, return_exceptions=True)
        each = (time.monotonic() - t0) / max(1, len(prompts))
        out = []
        for m in msgs:
            if isinstance(m, Exception):     # one failed call is an empty answer, recorded as such, not a crashed run
                out.append(Proposal(f"{FAILED}: {type(m).__name__}: {str(m)[:200]})", self.name, 0, each))
                continue
            usage = getattr(m, "usage_metadata", None) or {}
            out.append(Proposal(m.content if isinstance(m.content, str) else str(m.content), self.name,
                                int(usage.get("total_tokens", 0)), each))
        return out


def local_vllm(model: str, base_url: str = "http://127.0.0.1:8000/v1", temperature: float = 0.8,
               max_tokens: int = 2048, timeout: float = 600.0, thinking: bool = False):
    """A LangChain chat model for a model served by our vLLM server. Qwen3 thinks before answering unless told not to
    (chat_template_kwargs, which vLLM passes to the chat template); thinking costs ~2,000 tokens an answer on a T4."""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=model, base_url=base_url, api_key="EMPTY", temperature=temperature, max_tokens=max_tokens,
                      timeout=timeout, max_retries=2,
                      extra_body={"chat_template_kwargs": {"enable_thinking": thinking}})


class ChatServerProposer:
    """POSTs each prompt to an OpenAI-compatible /v1/chat/completions (our vLLM server), several at once."""

    def __init__(self, model: str, base_url: str, temperature: float = 0.8, max_tokens: int = 2048,
                 thinking: bool = False, concurrency: int = 16, timeout: float = 600.0):
        self.model, self.url = model, base_url.rstrip("/") + "/chat/completions"
        self.temperature, self.max_tokens, self.thinking = temperature, max_tokens, thinking
        self.concurrency, self.timeout, self.name = concurrency, timeout, model

    def _one(self, prompt: str) -> Proposal:
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}],
                "temperature": self.temperature, "max_tokens": self.max_tokens,
                "chat_template_kwargs": {"enable_thinking": self.thinking}}
        req = urllib.request.Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                d = json.loads(r.read())
        except OSError as e:                   # a failed call is an empty answer, recorded as such, not a crashed run
            return Proposal(f"{FAILED}: {e})", self.name, 0, time.monotonic() - t0)
        text = d["choices"][0]["message"].get("content") or ""
        return Proposal(text, self.name, int(d.get("usage", {}).get("total_tokens", 0)), time.monotonic() - t0)

    def propose(self, prompts: list[str]) -> list[Proposal]:
        with ThreadPoolExecutor(max(1, self.concurrency)) as ex:
            return list(ex.map(self._one, prompts))


def client_for(endpoint, temperature: float, prefer: str = "langchain"):
    """(client, kind) for one endpoint at one temperature."""
    if prefer == "langchain":
        try:
            chat = local_vllm(endpoint.model, base_url=endpoint.base_url, temperature=temperature,
                              max_tokens=endpoint.max_tokens, thinking=endpoint.thinking)
            return LangChainProposer(chat, name=endpoint.model, max_concurrency=endpoint.concurrency), "langchain"
        except ImportError:
            pass
    return ChatServerProposer(endpoint.model, endpoint.base_url, temperature, endpoint.max_tokens,
                              endpoint.thinking, endpoint.concurrency), "stdlib"


__all__ = ["Proposal", "LangChainProposer", "ChatServerProposer", "local_vllm", "client_for", "FAILED"]
