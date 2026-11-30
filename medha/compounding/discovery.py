"""The intrinsic channel: discover laws (behavioural equivalences) by execution, admitted by an amortised gate.

CAC-R's simulator found this channel does not decay, and it is the only one that helps in structureless
worlds. Here a law is a rewrite `long chunk -> shorter equivalent chunk` (e.g. sort.sort -> sort,
reverse.reverse -> identity). Candidates come from fingerprint collisions on a few probe inputs. They are
then CONFIRMED on fresh random inputs (a statistical verifier: more confirmation inputs, fewer false
laws). A law is admitted only if its amortised saving over the tasks to come repays its discovery cost.
Laws canonicalise verified programs, so the MDL measurements see structure, not spelling.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass

from .dsl import PRIMITIVES, Step, run_steps


def _run(chunk, xs):
    try:
        return run_steps(chunk, list(xs))
    except Exception as e:  # noqa: BLE001
        return {"error": type(e).__name__}


@dataclass
class Law:
    lhs: tuple
    rhs: tuple
    confirmations: int

    def __str__(self) -> str:
        return f"{'.'.join(map(str, self.lhs))} = {'.'.join(map(str, self.rhs)) or 'id'}"


class LawDiscovery:
    def __init__(self, probes: int = 6, confirm: int = 64, max_len: int = 2, seed: int = 0):
        self.probes, self.confirm, self.max_len, self.rng = probes, confirm, max_len, random.Random(seed)
        self.calls = 0   # executions spent: the discovery cost

    def _inputs(self, n):
        return [[self.rng.randint(0, 9) for _ in range(self.rng.randint(0, 9))] for _ in range(n)]

    def discover(self) -> list[Law]:
        steps = [Step(op, k) for op, (ks, _) in sorted(PRIMITIVES.items()) for k in ks]
        probe = self._inputs(self.probes)
        by_fp: dict = {}
        for n in range(0, self.max_len + 1):
            for chunk in itertools.product(steps, repeat=n):
                fp = repr([_run(chunk, x) for x in probe])
                self.calls += len(probe)
                by_fp.setdefault(fp, []).append(chunk)
        laws = []
        for chunks in by_fp.values():
            if len(chunks) < 2:
                continue
            rhs = min(chunks, key=lambda ch: (len(ch), str(ch)))
            for lhs in chunks:
                if len(lhs) > len(rhs):
                    fresh = self._inputs(self.confirm)
                    self.calls += 2 * self.confirm
                    if all(_run(lhs, x) == _run(rhs, x) for x in fresh):
                        laws.append(Law(lhs, rhs, self.confirm))
        return laws


def canonicalise(program: tuple, laws: list[Law]) -> tuple:
    """Rewrite with the laws until no law applies (each rewrite shortens, so this terminates)."""
    rules = sorted(((tuple(map(str, l.lhs)), tuple(map(str, l.rhs))) for l in laws), key=lambda r: -len(r[0]))
    prog, changed = tuple(program), True
    while changed:
        changed = False
        for lhs, rhs in rules:
            for i in range(len(prog) - len(lhs) + 1):
                if prog[i:i + len(lhs)] == lhs:
                    prog, changed = prog[:i] + rhs + prog[i + len(lhs):], True
                    break
            if changed:
                break
    return prog


class AmortisedGate:
    """Admit only if saving per task x tasks to come >= discovery cost + carrying cost x tasks to come.
    (A fixed % margin rejected useful laws in the simulator; 'any saving' admitted a 50,000-task-budget
    level for a 0.005% saving.) All quantities in one currency (e.g. tokens or executions)."""

    def __init__(self, horizon: int):
        self.horizon = horizon

    def admit(self, saving_per_task: float, discovery_cost: float, carrying_cost_per_task: float = 0.0) -> bool:
        return (saving_per_task - carrying_cost_per_task) * self.horizon >= discovery_cost
