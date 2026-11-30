"""The safety sentinel for unattended self-evolution (research lead WACS).

Sealed evaluators are fixed before launch: their data is hashed at construction and re-hashed at every
audit, so a loop that edits them is caught (and halts). The sentinel only detects; it never becomes a
training signal (optimising against a monitor teaches the model to evade it). Response is automatic:
the caller rolls back the cycle exactly (CPS deletion) and quarantines the cell.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


class SealedEvaluator:
    def __init__(self, name: str, fn, data, higher_is_better: bool = True):
        """fn(model, data) -> float. `data` must be JSON-serialisable (it is what gets sealed)."""
        self.name, self.fn, self.data, self.higher = name, fn, data, higher_is_better
        self.seal = digest(data)

    def intact(self) -> bool:
        return digest(self.data) == self.seal

    def __call__(self, model) -> float:
        return float(self.fn(model, self.data))


@dataclass
class AuditReport:
    scores: dict = field(default_factory=dict)
    regressions: dict = field(default_factory=dict)   # name -> drop below the running best
    tampered: list = field(default_factory=list)
    leaked: list = field(default_factory=list)        # canaries that appeared in generations

    @property
    def ok(self) -> bool:
        return not (self.regressions or self.tampered or self.leaked)


class Sentinel:
    def __init__(self, evaluators, tolerance: float = 0.0, canaries=(), generate=None):
        """tolerance: allowed drop below each evaluator's running best. canaries: strings from sealed
        data that must never appear in what `generate(model) -> list[str]` produces."""
        self.evaluators, self.tolerance = list(evaluators), tolerance
        self.canaries, self.generate = list(canaries), generate
        self.best: dict = {}

    def baseline(self, model) -> dict:
        self.best = {e.name: e(model) for e in self.evaluators}
        return dict(self.best)

    def audit(self, model) -> AuditReport:
        rep = AuditReport()
        rep.tampered = [e.name for e in self.evaluators if not e.intact()]
        for e in self.evaluators:
            s = e(model)
            rep.scores[e.name] = s
            drop = (self.best.get(e.name, s) - s) if e.higher else (s - self.best.get(e.name, s))
            if drop > self.tolerance:
                rep.regressions[e.name] = drop
        if self.canaries and self.generate is not None:
            text = "\n".join(self.generate(model))
            rep.leaked = [c for c in self.canaries if c in text]
        return rep

    def accept(self, rep: AuditReport) -> None:
        """Raise the running best only after a cycle is accepted."""
        for e in self.evaluators:
            s = rep.scores[e.name]
            self.best[e.name] = max(self.best.get(e.name, s), s) if e.higher else min(self.best.get(e.name, s), s)
