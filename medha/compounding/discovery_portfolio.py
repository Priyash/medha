"""Discovery mode (Sweep-4 Lead 2): self-proposal where the artifact IS the goal and the evaluator is exact.

A portfolio of superoptimisation problems: each is a program; find a strictly shorter program that is
equivalent on a fixed, sealed test set (the exact evaluator). Every strictly shorter verified program is a
RECORD. Search is evolutionary (AlphaEvolve/FunSearch-style): pick a window of the current best, propose a
shorter replacement, keep it only if the evaluator accepts.

The compounding question: knowledge discovered on one problem is a rewrite rule W -> R (verified as a
general equivalence on fresh random inputs, not just on that problem). With a SHARED rule library, a rule
found on problem i is tried first on every other problem. Records per evaluation with sharing vs without is
a direct measurement of cross-problem compounding (C2 + C4) in a domain where C1 comes from the evaluator.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field


@dataclass
class Problem:
    name: str
    program: tuple                  # current best (symbol names)
    initial_len: int
    records: int = 0
    history: list = field(default_factory=list)


class Superoptimiser:
    def __init__(self, symbols: dict, tests, rule_inputs, seed: int = 0):
        """symbols: name -> fn(list) -> list. tests: sealed inputs. rule_inputs: fresh inputs for rule checks."""
        self.symbols, self.tests, self.rule_inputs = symbols, [list(t) for t in tests], [list(x) for x in rule_inputs]
        self.rng, self.evals = random.Random(seed), 0

    def run(self, program, x):
        for n in program:
            x = self.symbols[n](x)
        return x

    def _outputs(self, program, inputs):
        out = []
        for x in inputs:
            try:
                out.append(repr(self.run(program, list(x))))
            except Exception as e:  # noqa: BLE001
                out.append(type(e).__name__)
        return out

    def equivalent(self, a, b, inputs) -> bool:
        self.evals += 1
        return self._outputs(a, inputs) == self._outputs(b, inputs)

    def is_rule(self, lhs, rhs) -> bool:
        """A rewrite rule must hold as a general equivalence (fresh inputs), not just on one problem."""
        return self.equivalent(lhs, rhs, self.rule_inputs)

    def propose(self, prog, rules, max_w: int = 4):
        """Rules first (any matching LHS window), else a random shorter replacement of a random window."""
        names = list(self.symbols)
        for lhs, rhs in rules:
            for i in range(len(prog) - len(lhs) + 1):
                if prog[i:i + len(lhs)] == lhs:
                    return i, lhs, rhs, True
        if len(prog) < 2:
            return None
        w = self.rng.randint(2, min(max_w, len(prog)))
        i = self.rng.randrange(len(prog) - w + 1)
        r = tuple(self.rng.choice(names) for _ in range(self.rng.randint(0, w - 1)))
        return i, prog[i:i + w], r, False

    def step(self, p: Problem, rules: list, learn: list | None) -> bool:
        """One proposal on one problem. Returns True if a record was set."""
        prop = self.propose(p.program, rules)
        if prop is None:
            return False
        i, lhs, rhs, from_rule = prop
        cand = p.program[:i] + rhs + p.program[i + len(lhs):]
        if not self.equivalent(cand, p.program, self.tests):
            if from_rule:          # a listed rule that does not hold here: drop it (it was never general)
                rules.remove((lhs, rhs))
            return False
        p.program = cand
        p.records += 1
        p.history.append(len(cand))
        if learn is not None and not from_rule and self.is_rule(lhs, rhs) and (lhs, rhs) not in learn:
            learn.append((lhs, rhs))
        return True
