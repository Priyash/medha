"""LLM pools through LangChain: any chat model LangChain can drive becomes a discovery Proposer.

    LangChainProposer(chat_model)            one model (any BaseChatModel), answers prompts in one .batch call
    local_vllm(model, base_url, ...)         a ChatOpenAI pointed at our own vLLM server (OpenAI-compatible, no key)

vLLM serves an OpenAI-compatible API, so the same proposer drives a 4B model on one T4 or a 32B one in NF4 over two,
offline, with no third-party service. Token counts come from each response's usage metadata (the cost ledger needs them).
Needs `langchain-core` (+ `langchain-openai` for local_vllm): the [discovery] extra.
"""

from __future__ import annotations

import time

from .propose import Proposal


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
                out.append(Proposal(f"(request failed: {type(m).__name__}: {str(m)[:200]})", self.name, 0, each))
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


__all__ = ["LangChainProposer", "local_vllm"]
