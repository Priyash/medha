"""Gateway.complete(role, prompts): route each prompt to a model, call it, fail over, enforce budgets, keep the ledger.

It is a discovery Proposer too: propose(prompts) is complete("propose", prompts), and feedback(label, reward) reaches the
router's policy. So the loop needs no change to run on a router instead of one fixed model.

Failover, LocalMesh's ladder without the cloud rung:
  1. retry the failed prompts once on the same endpoint;
  2. move to another endpoint of the same alias (another node);
  3. move to the other tier's first alias;
  4. park: the prompt gets a "request failed" answer, recorded like any failure.
An endpoint that fails is cooled down for `cooldown_s`, so later batches skip it instead of waiting on it.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field

from .client import FAILED, Proposal, client_for
from .registry import Endpoint, Registry
from .router import Arm


@dataclass
class Usage:
    calls: int = 0
    tokens: int = 0
    seconds: float = 0.0
    cost: float = 0.0                 # tokens x the endpoint's relative cost
    failures: int = 0
    by_label: dict = field(default_factory=lambda: defaultdict(int))


class Gateway:
    def __init__(self, registry: Registry, policy, client_factory=client_for, budgets: dict | None = None,
                 cooldown_s: float = 60.0, clock=time.monotonic):
        """budgets: role -> maximum calls (a role over budget gets parked answers, not more calls)."""
        self.reg, self.policy, self.factory = registry, policy, client_factory
        self.budgets, self.cooldown_s, self.clock = budgets or {}, cooldown_s, clock
        self.usage: dict[str, Usage] = defaultdict(Usage)
        self._clients: dict = {}
        self._down: dict[str, float] = {}              # base_url -> time it may be tried again
        self.kind = ""                                 # "langchain" | "stdlib" | a test client's name

    # ------------------------------------------------------------------ the Proposer interface
    def propose(self, prompts: list[str]) -> list[Proposal]:
        return self.complete("propose", prompts)

    def feedback(self, label: str, reward: float) -> None:
        self.policy.feedback(label, reward)

    # ------------------------------------------------------------------ routing and calling
    def complete(self, role: str, prompts: list[str]) -> list[Proposal]:
        out: list[Proposal | None] = [None] * len(prompts)
        cap = self.budgets.get(role)
        if cap is not None:
            room = max(0, cap - self.usage[role].calls)
            for i in range(room, len(prompts)):
                out[i] = Proposal(f"{FAILED}: the {role!r} budget of {cap} calls is spent)", "budget", 0, 0.0)
        arms = self.policy.choose(role, sum(o is None for o in out))
        groups: dict[Arm, list[int]] = defaultdict(list)
        for i, arm in zip([i for i, o in enumerate(out) if o is None], arms):
            groups[arm].append(i)
        for arm, idx in groups.items():
            for i, ans in zip(idx, self._call(arm, [prompts[i] for i in idx], role)):
                out[i] = ans
        return out

    def _ladder(self, arm: Arm) -> list[Endpoint]:
        same = self.reg.by_alias(arm.alias)
        other_tier = self.reg.failover_tier(same[0].tier)     # fast <-> heavy; coder -> fast, else heavy
        others = [e for e in self.reg.tier(other_tier)][:1]
        return same + others

    def _call(self, arm: Arm, prompts: list[str], role: str) -> list[Proposal]:
        todo = list(range(len(prompts)))
        out: list[Proposal | None] = [None] * len(prompts)
        for step, ep in enumerate(self._ladder(arm)):
            if not todo:
                break
            if self._down.get(ep.base_url, 0) > self.clock() and step < len(self._ladder(arm)) - 1:
                continue
            for attempt in range(2 if step == 0 else 1):        # rung 1: one retry on the arm's own endpoint
                answers = self._client(ep, arm.temperature).propose([prompts[i] for i in todo])
                failed = []
                for i, ans in zip(todo, answers):
                    if ans.text.startswith(FAILED):
                        failed.append(i)
                        out[i] = ans
                    else:
                        out[i] = Proposal(ans.text, arm.label if ep.alias == arm.alias else
                                          f"{ep.alias}@t{arm.temperature:g}", ans.tokens, ans.seconds)
                        self._account(role, ep, out[i])
                self.usage[role].failures += len(failed)
                todo = failed
                if not todo:
                    break
            if todo:
                self._down[ep.base_url] = self.clock() + self.cooldown_s
        return [o if o is not None else Proposal(f"{FAILED}: no endpoint answered)", arm.label, 0, 0.0) for o in out]

    def _client(self, ep: Endpoint, temperature: float):
        key = (ep.base_url, ep.model, temperature)
        if key not in self._clients:
            self._clients[key], self.kind = self.factory(ep, temperature)
        return self._clients[key]

    def _account(self, role: str, ep: Endpoint, ans: Proposal) -> None:
        u = self.usage[role]
        u.calls += 1
        u.tokens += ans.tokens
        u.seconds += ans.seconds
        u.cost += ans.tokens * ep.cost
        u.by_label[ans.model] += 1

    def ledger(self) -> dict:
        return {role: {"calls": u.calls, "tokens": u.tokens, "seconds": round(u.seconds, 2), "cost": round(u.cost),
                       "failures": u.failures, "by_label": dict(u.by_label)} for role, u in self.usage.items()}


__all__ = ["Gateway", "Usage"]
