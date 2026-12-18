"""Choosing the model for a call, before it is made.

An Arm is one choice: an alias and a temperature. A Policy picks one arm per prompt and learns from feedback.

    FixedPolicy    always the same arm (a single-model run, and the bake-off's arms)
    RulesPolicy    role -> tier (LocalMesh's "rules first"): the fast tier for volume (the coder tier instead, when
                   one is served), the heavy one for planning and reflection, and every k-th proposal from the heavy
                   tier (AlphaEvolve's Flash + Pro mix)
    BanditPolicy   UCB1 over arms. The reward is 1 when a child beats its parent. An arm is chosen by
                   (mean reward + exploration bonus) / cost, so a 14B model must improve about 3.5x as often per call as
                   a 4B one to be picked (ShinkaEvolve's bandit, made cost-aware; research/digests/shinka_evolve.md L257-264)

Feedback comes from the caller (the discovery loop): feedback(label, reward). The label is the arm's name, which the
proposal also carries, so the archive records which arm wrote each program.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .registry import Registry


@dataclass(frozen=True)
class Arm:
    alias: str
    temperature: float

    @property
    def label(self) -> str:
        return f"{self.alias}@t{self.temperature:g}"


def arms_of(reg: Registry, aliases=None) -> list[Arm]:
    out = []
    for alias in aliases or reg.aliases():
        e = reg.by_alias(alias)[0]
        out += [Arm(alias, t) for t in e.temperatures]
    return out


class FixedPolicy:
    def __init__(self, arm: Arm):
        self.arm = arm

    def choose(self, role: str, n: int) -> list[Arm]:
        return [self.arm] * n

    def feedback(self, label: str, reward: float) -> None:
        pass


class RulesPolicy:
    HEAVY_ROLES = ("plan", "reflect", "review")

    def __init__(self, reg: Registry, heavy_every: int = 4):
        # proposals go to the coder tier when one is served, else the fast tier (registry.ROLE_TIERS)
        volume = "coder" if reg.tier("coder") else "fast"
        self.fast, self.heavy = arms_of(reg, _aliases(reg, volume)), arms_of(reg, _aliases(reg, "heavy"))
        if not self.fast and not self.heavy:
            raise ValueError("the registry serves no model")
        self.heavy_every, self.count = heavy_every, 0

    def choose(self, role: str, n: int) -> list[Arm]:
        if role in self.HEAVY_ROLES:
            return [(self.heavy or self.fast)[0]] * n
        out = []
        for _ in range(n):
            self.count += 1
            use_heavy = self.heavy and (not self.fast or (self.heavy_every and self.count % self.heavy_every == 0))
            pool = self.heavy if use_heavy else self.fast
            out.append(pool[self.count % len(pool)])
        return out

    def feedback(self, label: str, reward: float) -> None:
        pass


class BanditPolicy:
    def __init__(self, reg: Registry, arms: list[Arm] | None = None, c: float = 1.0, seed: int = 0):
        self.arms = arms or arms_of(reg)
        self.cost = {a.label: reg.by_alias(a.alias)[0].cost for a in self.arms}
        self.n = {a.label: 0 for a in self.arms}
        self.r = {a.label: 0.0 for a in self.arms}
        self.c, self.rng = c, random.Random(seed)
        self.pending = {a.label: 0 for a in self.arms}       # chosen but not yet rewarded (a batch picks many at once)

    def value(self, a: Arm, total: int) -> float:
        seen = self.n[a.label] + self.pending[a.label]
        if seen == 0:
            return math.inf
        mean = self.r[a.label] / max(1, self.n[a.label])
        return (mean + self.c * math.sqrt(math.log(max(2, total)) / seen)) / self.cost[a.label]

    def choose(self, role: str, n: int) -> list[Arm]:
        out = []
        for _ in range(n):
            total = sum(self.n.values()) + sum(self.pending.values()) + 1
            best = max(self.value(a, total) for a in self.arms)
            pick = self.rng.choice([a for a in self.arms if self.value(a, total) == best])
            self.pending[pick.label] += 1
            out.append(pick)
        return out

    def feedback(self, label: str, reward: float) -> None:
        if label not in self.n:
            return
        self.pending[label] = max(0, self.pending[label] - 1)
        self.n[label] += 1
        self.r[label] += reward

    def table(self) -> dict:
        return {a.label: {"calls": self.n[a.label], "mean": self.r[a.label] / max(1, self.n[a.label]),
                          "cost": self.cost[a.label]} for a in self.arms}


def _aliases(reg: Registry, tier: str) -> list[str]:
    return list(dict.fromkeys(e.alias for e in reg.tier(tier)))


__all__ = ["Arm", "arms_of", "FixedPolicy", "RulesPolicy", "BanditPolicy"]
