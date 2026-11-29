"""A procedural world of list programs: the Stage 1 domain for Certified Abstraction Compounding (CAC).

Each task is a hidden composition of list primitives, shown to the solver only through input/output
examples (programming by example, as in DreamCoder). Depth = number of composed primitives, so
difficulty is controlled and the space is combinatorially unbounded. Reusable sub-compositions are
exactly what a library of abstractions can shorten.

Ground truth is the hidden program itself, executed in Python: no model ever judges correctness.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

# name -> (parameter values, python expression over `xs` with {k})
PRIMITIVES: dict[str, tuple[tuple, str]] = {
    "add": ((1, 2, 3, 4, 5), "[x + {k} for x in xs]"),
    "mul": ((2, 3), "[x * {k} for x in xs]"),
    "square": ((None,), "[x * x for x in xs]"),
    "keep_even": ((None,), "[x for x in xs if x % 2 == 0]"),
    "keep_odd": ((None,), "[x for x in xs if x % 2 == 1]"),
    "keep_gt": ((0, 2, 4, 6), "[x for x in xs if x > {k}]"),
    "reverse": ((None,), "xs[::-1]"),
    "sort": ((None,), "sorted(xs)"),
    "take": ((2, 3, 4), "xs[:{k}]"),
    "drop": ((1, 2), "xs[{k}:]"),
    "cumsum": ((None,), "[sum(xs[:i + 1]) for i in range(len(xs))]"),
    "dedupe": ((None,), "list(dict.fromkeys(xs))"),
}


@dataclass(frozen=True)
class Step:
    op: str
    k: int | None = None

    def code(self) -> str:
        return PRIMITIVES[self.op][1].format(k=self.k)

    def __str__(self) -> str:
        return self.op if self.k is None else f"{self.op}({self.k})"


@dataclass
class Task:
    uid: str
    steps: tuple[Step, ...]
    examples: list[tuple[list[int], list[int]]]   # shown to the solver
    tests: list[tuple[list[int], list[int]]]      # hidden, used only to verify
    meta: dict = field(default_factory=dict)

    @property
    def depth(self) -> int:
        return len(self.steps)

    def reference_code(self) -> str:
        body = "\n".join(f"    xs = {s.code()}" for s in self.steps)
        return f"def solve(xs):\n{body}\n    return xs\n"


def run_steps(steps, xs: list[int]) -> list[int]:
    safe = {"sum": sum, "range": range, "len": len, "sorted": sorted, "list": list, "dict": dict}
    for s in steps:
        # xs goes in the globals: before Python 3.12, comprehensions cannot see eval's locals
        xs = eval(s.code(), {"__builtins__": safe, "xs": xs})
    return xs


class TaskGenerator:
    """Deterministic streams of tasks. Separate seeds give disjoint training, validation and sealed streams."""

    def __init__(self, seed: int, n_examples: int = 4, n_tests: int = 8):
        self.rng = random.Random(seed)
        self.seed, self.n_examples, self.n_tests = seed, n_examples, n_tests
        self.count = 0

    def _step(self) -> Step:
        op = self.rng.choice(sorted(PRIMITIVES))
        return Step(op, self.rng.choice(PRIMITIVES[op][0]))

    def _input(self) -> list[int]:
        return [self.rng.randint(0, 9) for _ in range(self.rng.randint(5, 8))]

    def task(self, depth: int) -> Task:
        while True:
            steps = tuple(self._step() for _ in range(depth))
            pairs = [(xs, run_steps(steps, xs)) for xs in (self._input() for _ in range(self.n_examples + self.n_tests))]
            outs = {tuple(o) for _, o in pairs}
            if len(outs) > 2 and all(len(o) > 0 for _, o in pairs):  # informative, non-degenerate
                self.count += 1
                return Task(f"s{self.seed}-{self.count}", steps, pairs[: self.n_examples], pairs[self.n_examples:],
                            {"depth": depth})

    def batch(self, depths) -> list[Task]:
        return [self.task(d) for d in depths]
