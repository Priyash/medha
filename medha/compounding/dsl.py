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
    """Deterministic streams of tasks. Separate seeds give disjoint training, validation and sealed streams.

    grammar="iid": every step is drawn independently. There are no shared subroutines, so this is the
        NULL stream: a library can only memorise, not compress (the source-coding guardrail should refuse
        to mine it).
    grammar="latent": tasks are built from a hidden set of routines (2-3 step chunks, Zipf-weighted,
        fixed by `grammar_seed` and shared by every stream with that seed), with occasional single
        primitives. This is the STRUCTURED stream, where abstractions can genuinely compound.
    """

    def __init__(self, seed: int, n_examples: int = 4, n_tests: int = 8, grammar: str = "iid",
                 grammar_seed: int = 0, n_routines: int = 8, p_primitive: float = 0.2):
        if grammar not in ("iid", "latent", "growing"):
            raise ValueError("grammar must be 'iid', 'latent' or 'growing'")
        self.rng = random.Random(seed)
        self.seed, self.n_examples, self.n_tests, self.grammar = seed, n_examples, n_tests, grammar
        self.count, self.p_primitive = 0, p_primitive
        g = random.Random(10_000 + grammar_seed)
        self._grammar_rng = g
        self.routines = [tuple(self._step(g) for _ in range(g.choice([2, 3]))) for _ in range(n_routines)]
        self.weights = [1 / (i + 1) for i in range(n_routines)]   # Zipf: a few routines dominate

    def grow(self, n: int = 2, max_len: int = 6) -> list:
        """Stage 1b (grammar="growing"): add n routines, each a composition of two existing ones, biased to
        the newest (hierarchical: parents must be known to reach the children). Deterministic per
        grammar_seed, so the train, validation and sealed streams grow identically. New routines get the
        highest weight: the world keeps moving to its newest structure."""
        g, new = self._grammar_rng, []
        for _ in range(n):
            recent = self.routines[-4:]
            a, b = g.choice(recent), g.choice(self.routines)
            r = (a + b)[:max_len]
            if r not in self.routines:
                self.routines.append(r)
                new.append(r)
        top = max(self.weights)
        self.weights += [top * 1.5] * len(new)
        return new

    def _step(self, rng=None) -> Step:
        rng = rng or self.rng
        op = rng.choice(sorted(PRIMITIVES))
        return Step(op, rng.choice(PRIMITIVES[op][0]))

    def _steps(self, depth: int) -> tuple:
        if self.grammar == "iid":
            return tuple(self._step() for _ in range(depth))
        # "latent" and "growing" both build tasks from the routines
        out: list = []
        while len(out) < depth:
            if self.rng.random() < self.p_primitive:
                out.append(self._step())
            else:
                out.extend(self.rng.choices(self.routines, self.weights)[0])
        return tuple(out[:depth])

    def _input(self) -> list[int]:
        return [self.rng.randint(0, 9) for _ in range(self.rng.randint(5, 8))]

    def task(self, depth: int) -> Task:
        while True:
            steps = self._steps(depth)
            pairs = [(xs, run_steps(steps, xs)) for xs in (self._input() for _ in range(self.n_examples + self.n_tests))]
            outs = {tuple(o) for _, o in pairs}
            if len(outs) > 2 and all(len(o) > 0 for _, o in pairs):  # informative, non-degenerate
                self.count += 1
                return Task(f"s{self.seed}-{self.count}", steps, pairs[: self.n_examples], pairs[self.n_examples:],
                            {"depth": depth})

    def batch(self, depths) -> list[Task]:
        return [self.task(d) for d in depths]
