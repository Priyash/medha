"""Where proposals come from: one interface for every LLM pool, and a scripted stand-in for tests.

    Proposer.propose(prompts) -> list[Proposal]     one answer per prompt, with its cost

Implementations:
    ScriptedProposer    deterministic answers for tests and CPU runs of the loop (NOT evidence)
    ControlProposer     the seed-only control: the seed program, rerun unchanged
    MutationProposer    the mutation control: the seed program with its tunable constants perturbed
    FamilyControlProposer   (family_control.py) the structured-search control for structured-family problems: random
                        families from a fixed grammar of building blocks, or recombinations of archive families
    medha.gateway.Gateway   every real model: routed per call, with failover, budgets and the ledger
"""

from __future__ import annotations

import math
import random
import re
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


class ControlProposer:
    """The seed-only control (DISCOVERY_PLAN session 2): every child is the seed program itself, so the loop reruns it
    from the current best construction with a fresh evaluation seed. A numbered comment makes each copy distinct for the
    repeat check. No model is called; any gain of an LLM arm over this one is the LLM's."""

    def __init__(self, seed_code: str, name: str = "control"):
        self.code, self.name, self.calls = seed_code.rstrip() + "\n", name, 0

    def propose(self, prompts: list[str]) -> list[Proposal]:
        out = []
        for _ in prompts:
            self.calls += 1
            out.append(Proposal(f"```python\n{self.code}# control run {self.calls}\n```", self.name, 0, 0.0))
        return out


CONSTANT = re.compile(r"^(?P<name>[A-Z][A-Z0-9_]*)(?P<eq>\s*=\s*)(?P<num>[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"
                      r"(?P<rest>\s*(?:#.*)?)$", re.M)


def tunable_constants(code: str) -> dict[str, str]:
    """The module-level numeric constants a parametric mutation may change: NAME = <number> at the start of a line, with
    NAME in capitals and not starting with MAX_ (the seed programs' convention for limits that must stay fixed)."""
    return {m["name"]: m["num"] for m in CONSTANT.finditer(code) if not m["name"].startswith("MAX_")}


class MutationProposer:
    """The no-LLM mutation control: every child is the seed program with its tunable numeric constants perturbed
    (parametric mutation, the classical evolutionary baseline). Each constant is redrawn with probability `rate` (at
    least one per child) by a log-normal factor exp(sigma * N(0, 1)); integers stay integers >= 1. Mutations are always of the
    seed, never compounded. Same output format as ControlProposer; any gain of an LLM arm over this one is more than
    hyperparameter search."""

    def __init__(self, seed_code: str, sigma: float = 0.5, rate: float = 0.3, seed: int = 0, name: str = "mutate"):
        self.code, self.name, self.calls = seed_code.rstrip() + "\n", name, 0
        self.sigma, self.rate, self.rng = sigma, rate, random.Random(seed)
        self.names = list(tunable_constants(self.code))
        if not self.names:
            raise ValueError("the seed program has no tunable NAME = <number> constants to mutate")

    def _draw(self, num: str) -> str:
        f = math.exp(self.sigma * self.rng.gauss(0.0, 1.0))
        if re.fullmatch(r"[-+]?\d+", num):
            return str(max(1, round(int(num) * f))) if int(num) > 0 else num
        return repr(float(num) * f)

    def mutate(self) -> tuple[str, dict[str, str]]:
        """(the mutated program, {name: new value} for the constants that changed)."""
        pick = [n for n in self.names if self.rng.random() < self.rate] or [self.rng.choice(self.names)]
        changed: dict[str, str] = {}

        def sub(m):
            if m["name"] not in pick:
                return m[0]
            changed[m["name"]] = self._draw(m["num"])
            return f"{m['name']}{m['eq']}{changed[m['name']]}{m['rest']}"

        return CONSTANT.sub(sub, self.code), changed

    def propose(self, prompts: list[str]) -> list[Proposal]:
        out = []
        for _ in prompts:
            self.calls += 1
            code, changed = self.mutate()
            note = ", ".join(f"{k}={v}" for k, v in changed.items())
            out.append(Proposal(f"```python\n{code}# mutation run {self.calls}: {note}\n```", self.name, 0, 0.0))
        return out


__all__ = ["Proposal", "Proposer", "ScriptedProposer", "ControlProposer", "MutationProposer", "tunable_constants"]
