"""CAC-G across generations (reports/CAC at scale.md, section 2): the controller around the compile step.

    SLEEP-B  reanalyse: re-solve every stored trace with the CURRENT library, keep the shortest verified one
             (accumulate, never replace); then compile (compile.py) into a student
    GATE     GenerationGate (compile.py) + safety + optional human approval; promote the student to
             generation g+1 with a kept checkpoint, or roll back EXACTLY to weights_g
    TURNOVER retire helpers the new weights have absorbed (archived, revocable), so the prompt shrinks and
             mining restarts at the new frontier
    GROWTH   trigger a function-preserving size increase only when capacity is measured to bind
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field


@dataclass
class Generation:
    index: int
    weights: object                       # a model, or a state dict
    library: dict = field(default_factory=dict)
    notes: dict = field(default_factory=dict)


class GenerationManager:
    def __init__(self, base_weights, require_human: bool = False):
        self.history: list[Generation] = [Generation(0, copy.deepcopy(base_weights))]
        self.archive: dict = {}               # retired helpers, revocable (name -> entry)
        self.require_human = require_human
        self.failures: list = []

    @property
    def current(self) -> Generation:
        return self.history[-1]

    # ---------------------------------------------------------------- SLEEP-B
    @staticmethod
    def reanalyse(traces, resolve) -> list:
        """traces: [(task, solution)]. resolve(task) -> a verified solution with the current library, or None.
        Keeps whichever is shorter; nothing is ever dropped (accumulate, not replace)."""
        out = []
        for task, old in traces:
            new = resolve(task)
            out.append((task, new if new is not None and len(new) < len(old) else old))
        return out

    # ---------------------------------------------------------------- GATE
    def promote(self, student, decision, safety_ok: bool = True, human_ok: bool | None = None,
                library: dict | None = None) -> Generation:
        """decision: compile.GateDecision. Returns the generation now in force (new, or the kept old one)."""
        reasons = list(decision.reasons)
        if not safety_ok:
            reasons.append("safety suite / probes / canaries failed")
        if self.require_human and not human_ok:
            reasons.append("awaiting human approval")
        if reasons:
            self.failures.append({"from": self.current.index, "reasons": reasons})
            return self.current                      # exact rollback: weights_g was never modified
        g = Generation(self.current.index + 1, student, dict(library if library is not None else self.current.library))
        self.history.append(g)
        return g

    def rollback(self, to: int) -> Generation:
        """Return to any kept generation exactly (checkpoints are never mutated)."""
        keep = [g for g in self.history if g.index <= to]
        if not keep:
            raise ValueError(f"no generation {to}")
        self.history = keep
        return self.current

    # ---------------------------------------------------------------- TURNOVER
    def turnover(self, library: dict, absorbed) -> dict:
        """absorbed(name) -> True if the new weights, WITHOUT the library, solve the sealed tasks that used
        this helper at >= the library-assisted rate. Those helpers are archived (revocable) and removed."""
        kept = {}
        for name, entry in library.items():
            if absorbed(name):
                self.archive[name] = entry
            else:
                kept[name] = entry
        self.current.library = kept
        return kept

    def restore(self, name: str):
        """Revoke a retirement: put an archived helper back (e.g. if a later generation lost the skill)."""
        entry = self.archive.pop(name)
        self.current.library[name] = entry
        return entry

    # ---------------------------------------------------------------- GROWTH
    @staticmethod
    def capacity_binds(student_losses, reference_loss: float, gates, patience: int = 3, tol: float = 0.01) -> bool:
        """Grow only when capacity is measured to bind (CAC-G):
        (a) the student's compile loss has plateaued (no improvement > tol over `patience` evals) ABOVE the
            loss of a 2x-parameter reference model on the same corpus, or
        (b) the last two generation gates failed on the margin criterion but passed the compilation ratio."""
        plateau = (len(student_losses) > patience and
                   min(student_losses[:-patience]) - min(student_losses[-patience:]) <= tol and
                   min(student_losses) > reference_loss + tol)
        two = [g for g in gates[-2:]]
        margin_not_ratio = len(two) == 2 and all(
            any("pass@1" in r for r in g.reasons) and not any("compilation ratio" in r for r in g.reasons) for g in two)
        return plateau or margin_not_ratio
