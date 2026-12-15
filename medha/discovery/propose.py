"""Where proposals come from: one interface for every LLM pool, and a scripted stand-in for tests.

    Proposer.propose(prompts) -> list[Proposal]     one answer per prompt, with its cost

Implementations:
    ScriptedProposer    deterministic answers for tests and CPU runs of the loop (NOT evidence)
    medha.gateway.Gateway   every real model: routed per call, with failover, budgets and the ledger
"""

from __future__ import annotations

from typing import Protocol

from ..gateway.client import Proposal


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


__all__ = ["Proposal", "Proposer", "ScriptedProposer"]
