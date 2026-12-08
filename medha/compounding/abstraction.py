"""Sleep: mine verified solutions for abstractions, and admit only those that earn their place.

Admission test (after Cao & Yang 2026 and DreamCoder), applied on a VALIDATION stream the miner never saw:
  1. safety     - the helper passes the sandbox's static check and runs deterministically,
  2. extension  - with the helper in the library, the solver solves at least as many validation
                  tasks and at lower total cost (cost includes the helper's own prompt tokens,
                  so a helper must repay its description length: amortised compression),
  3. use        - the solver actually calls it in at least `min_use` of the validation solves.
The CONSOLIDATE-EVERYTHING arm skips 2 and 3. The NO-ABSTRACTION arm never mines.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .backends import LLMBackend
from .library import Entry, Library, bundle_dependencies, parse_functions
from .sandbox import Executor, static_check

MINE_PROMPT = """Here are verified solutions to related list-transformation tasks:

{solutions}

Propose helper functions `name(xs)` that capture steps these solutions repeat, so future solutions get
shorter. Each helper takes one list and returns a list. Plain Python, no imports. Give at most {k}
helpers, each in its own ```python block, with a short descriptive name."""


@dataclass
class Decision:
    name: str
    admitted: bool
    reason: str
    evidence: dict


class Miner:
    def __init__(self, backend: LLMBackend, k: int = 3, max_tokens: int = 512):
        self.backend, self.k, self.max_tokens = backend, k, max_tokens
        self.last_tokens = 0

    def propose(self, solutions: list[str]) -> list[tuple[str, str]]:
        prompt = MINE_PROMPT.format(solutions="\n\n".join(solutions[-12:]), k=self.k)
        prompt = "Propose helper functions.\n" + prompt  # the scripted double keys on this phrase
        comp = self.backend.generate(prompt, 1, self.max_tokens, 0.3)[0]
        self.last_tokens = comp.prompt_tokens + comp.output_tokens
        # composites carry the sibling helpers they call; a proposed solve() is never a library entry
        funcs = [f for f in bundle_dependencies(parse_functions(comp.text)) if f[0] != "solve"]
        return funcs[: self.k]


class AdmissionTest:
    def __init__(self, solver, executor: Executor, min_use: float = 0.1, samples: int = 4, fingerprint=None):
        """fingerprint: a BehaviouralFingerprint; if given, helpers that compute the same function as a
        primitive or an existing entry are rejected as aliases (checked by behaviour, not syntax)."""
        self.solver, self.executor, self.min_use, self.samples = solver, executor, min_use, samples
        self.fingerprint = fingerprint

    def standalone(self, src: str) -> str:
        """A helper with what it may call: with Config.llm_primitives a proposed helper may use the primitives."""
        if getattr(self.solver, "primitives", False):
            from .solver import PRIMITIVE_SOURCE
            return PRIMITIVE_SOURCE + "\n" + src
        return src

    def safe(self, name: str, src: str) -> str:
        probe = f"{self.standalone(src)}\ndef solve(xs):\n    return {name}(xs)\n"
        if static_check(probe):
            return static_check(probe)
        rng = random.Random(0)
        cases = [[rng.randint(0, 9) for _ in range(6)] for _ in range(5)]
        a, b = self.executor.run(probe, cases), self.executor.run(probe, cases)
        return "" if a is not None and a == b and not any(isinstance(o, dict) for o in a) else "crashes or nondeterministic"

    def evaluate(self, library: Library, validation) -> tuple[int, int]:
        solved, cost = 0, 0
        for at in self.solver.attempt_many(validation, library, samples=self.samples):
            solved += at.solved
            cost += at.cost
        return solved, cost

    def decide(self, name: str, src: str, library: Library, validation, cycle: int,
               baseline: tuple[int, int] | None = None) -> Decision:
        if name in library.entries:
            return Decision(name, False, "duplicate name", {})
        reason = self.safe(name, src)
        if not reason and self.fingerprint is not None:
            reason = self.fingerprint.alias(name, self.standalone(src), library.entries)
        if reason:
            return Decision(name, False, reason, {})
        base_solved, base_cost = baseline or self.evaluate(library, validation)
        trial = Library(library.max_entries)
        trial.entries = dict(library.entries)
        trial.entries[name] = Entry(name, src, cycle)
        solved, cost = self.evaluate(trial, validation)
        uses = trial.entries[name].uses
        ev = {"base_solved": base_solved, "base_cost": base_cost, "solved": solved, "cost": cost, "uses": uses}
        if solved < base_solved or (solved == base_solved and cost >= base_cost):
            return Decision(name, False, "does not extend feasibility or cut cost", ev)
        if uses < self.min_use * max(solved, 1):
            return Decision(name, False, "rarely used", ev)
        return Decision(name, True, "admitted", ev)
