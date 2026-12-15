"""Where proposals come from: one interface for every LLM pool, and a scripted stand-in for tests.

    Proposer.propose(prompts) -> list[Proposal]     one answer per prompt, with its cost

Implementations:
    ScriptedProposer    deterministic answers for tests and CPU runs of the loop (NOT evidence)
    ChatServerProposer  the local vLLM server's chat endpoint with the standard library only: the fallback when LangChain
                        is not installed (llm.LangChainProposer is the default)
"""

from __future__ import annotations

import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Proposal:
    text: str
    model: str
    tokens: int = 0
    seconds: float = 0.0


class Proposer(Protocol):
    def propose(self, prompts: list[str]) -> list[Proposal]: ...


class ScriptedProposer:
    """Answers with the given programs in turn, each in a ```python fence, as a model would."""

    def __init__(self, programs: list[str], name: str = "scripted"):
        self.programs, self.name, self.calls = list(programs), name, 0

    def propose(self, prompts: list[str]) -> list[Proposal]:
        out = []
        for p in prompts:
            code = self.programs[self.calls % len(self.programs)]
            self.calls += 1
            out.append(Proposal(f"Here is a better program.\n```python\n{code}\n```", self.name, len(p) // 4 + 200))
        return out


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
            return Proposal(f"(request failed: {e})", self.name, 0, time.monotonic() - t0)
        text = d["choices"][0]["message"].get("content") or ""
        return Proposal(text, self.name, int(d.get("usage", {}).get("total_tokens", 0)), time.monotonic() - t0)

    def propose(self, prompts: list[str]) -> list[Proposal]:
        with ThreadPoolExecutor(max(1, self.concurrency)) as ex:
            return list(ex.map(self._one, prompts))


__all__ = ["Proposal", "Proposer", "ScriptedProposer", "ChatServerProposer"]
