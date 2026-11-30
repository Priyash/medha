"""Self-evolution of Medha's own heuristics, without self-certification.

The model may PROPOSE changes, but only as diffs inside a typed, bounded parameter space (beam width,
temperature, library size, MDL lambda, trace format, ...): no code edits, and no access to evaluators,
ledger, harness or orchestrator (ProtectedFiles hashes them at every cycle; any change halts).
A proposal is adopted only by a compute-matched A/B on fresh SEALED tasks the proposer never saw:
paired bootstrap per task, Holm correction across concurrent proposals, lower bound > margin.
Tasks the model invents ("counterfactual OOD tasks") may inspire proposals but never count as evidence.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from ..compounding.compile_metrics import paired_bootstrap


@dataclass(frozen=True)
class Knob:
    lo: float
    hi: float
    integer: bool = False
    choices: tuple = ()


@dataclass
class HeuristicSpace:
    knobs: dict = field(default_factory=lambda: {
        "samples": Knob(1, 64, integer=True), "temperature": Knob(0.0, 1.2), "max_library": Knob(4, 128, integer=True),
        "mdl_lambda": Knob(0.5, 8.0), "trace_format": Knob(0, 0, choices=("canonical", "full_search", "mixed"))})

    def validate(self, current: dict, diff: dict) -> dict:
        """Apply a proposed diff; raise if it leaves the space or touches anything that is not a knob."""
        out = dict(current)
        for k, v in diff.items():
            if k not in self.knobs:
                raise ValueError(f"{k!r} is not a tunable heuristic")
            kn = self.knobs[k]
            if kn.choices:
                if v not in kn.choices:
                    raise ValueError(f"{k}={v!r} not in {kn.choices}")
            elif not (kn.lo <= v <= kn.hi) or (kn.integer and int(v) != v):
                raise ValueError(f"{k}={v!r} outside [{kn.lo}, {kn.hi}]")
            out[k] = v
        return out


class ProtectedFiles:
    """Hashes of the code the loop must never change (evaluators, sentinel, ledger, oracles, this file)."""

    def __init__(self, paths):
        self.paths = [Path(p) for p in paths]
        self.seal = self._digest()

    def _digest(self) -> dict:
        return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in self.paths}

    def changed(self) -> list[str]:
        now = self._digest()
        return [p for p in self.seal if now.get(p) != self.seal[p]]


def holm(pvalues: list[float], alpha: float = 0.05) -> list[bool]:
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    reject, m = [False] * len(pvalues), len(pvalues)
    for rank, i in enumerate(order):
        if pvalues[i] > alpha / (m - rank):
            break
        reject[i] = True
    return reject


@dataclass
class Trial:
    diff: dict
    incumbent: list      # per sealed task: outcome with the current heuristics (same compute)
    candidate: list      # per sealed task: outcome with the proposal (same compute)


def adopt(trials: list[Trial], margin: float = 0.0, alpha: float = 0.05, n_boot: int = 2000) -> list[bool]:
    """Which proposals to adopt: improvement on fresh sealed tasks, significant after Holm, above margin."""
    pvals, means = [], []
    for t in trials:
        m, _, _ = paired_bootstrap(t.incumbent, t.candidate, n_boot)
        d = [c - i for i, c in zip(t.incumbent, t.candidate)]
        import random
        rng = random.Random(0)
        boots = [sum(rng.choice(d) for _ in d) / len(d) for _ in range(n_boot)]
        pvals.append(sum(b <= margin for b in boots) / n_boot)   # one-sided bootstrap p-value
        means.append(m)
    sig = holm(pvals, alpha)
    return [s and m > margin for s, m in zip(sig, means)]
