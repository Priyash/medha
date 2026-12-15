"""A procedural world of list programs: the Stage 1 domain for Certified Abstraction Compounding (CAC).

Each task is a hidden composition of list primitives, shown to the solver only through input/output
examples (programming by example, as in DreamCoder). Depth = number of composed primitives, so
difficulty is controlled and the space is combinatorially unbounded. Reusable sub-compositions are
exactly what a library of abstractions can shorten.

Ground truth is the hidden program itself, executed in Python: no model ever judges correctness.
"""

from __future__ import annotations

import random
import sys
from dataclasses import dataclass, field

# Deep programs make huge integers: each `square` doubles the digits, so about 13 of them (deep tasks in the
# open-ended world) pass 4,300 digits, and Python >= 3.11 then refuses int -> str (prompts, logs, JSON records),
# crashing the run (seed 145 of the 12 Dec confirmation). That limit guards against parsing untrusted text; these
# integers are made here, never parsed, so it is lifted. Nothing changes for a value that printed before.
if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)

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


_VIABILITY_INPUTS = [[random.Random(1_000 + i).randint(0, 9) for _ in range(5 + i % 4)] for i in range(12)]


def viable(steps) -> bool:
    """Can a routine appear in tasks? The task filter needs non-empty, varied outputs; a routine that empties most
    inputs would be added to the world but never shown (the simulator review found ~22% of late concepts hidden
    that way). Fixed inputs, so every stream of a grammar seed decides identically."""
    outs = [tuple(run_steps(steps, xs)) for xs in _VIABILITY_INPUTS]
    return sum(1 for o in outs if o) >= 10 and len(set(outs)) > 2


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
                 grammar_seed: int = 0, n_routines: int = 8, p_primitive: float = 0.2,
                 irreducible: bool = False, depth_cap: int = 4, growth: str = "compose", whole: bool = False,
                 ladder_width: int = 1, ladder_len: int = 0):
        """irreducible: accept a task of depth d only if no program of fewer steps computes the same function
            (checked exactly up to `depth_cap` steps with depth.FunctionTable; deeper tasks are guaranteed only to
            need more than `depth_cap`). Every task then records meta["min_depth"]. Off by default, so the Stage 1
            streams stay exactly as pre-registered.
        growth: "compose" (default) or "truncate", the pre-9-Dec rule kept only to reproduce old runs.
        whole: (13 Dec, the whole-routine world; research/UNBOUNDED.md) a task is a concatenation of COMPLETE routines
            whose lengths add up to exactly the depth asked for, never one cut part-way through. The default (cut) world
            shows most routines only by their first steps; this one shows each routine whole, so it separates "the
            system cannot see a routine's structure" from "the system cannot absorb what it sees". A lone primitive
            fills a gap no routine fits (always at a remaining depth of 1, and with probability `p_primitive` between
            routines, as in the cut world). Off by default: every earlier stream is unchanged.
        grammar="ladder": (13 Dec; research/UNBOUNDED.md) the world is `ladder_width` fixed hidden programs of
            LADDER_LEN steps, "lineages", and a task of depth d is the first d steps of one of them. Nothing grows: the
            ladder never ends within the depth the learner can reach, and each rung (depth) is the one before plus a
            single step, so what is learnt at depth d is exactly what depth d + 1 needs. It is the cleanest world in
            which a library can compound, built to ask whether the loop's price per level stays flat when it can.
            `ladder_len` (0 = LADDER_LEN, 96) makes the lineages longer: the 96-step world ends where the best runs get to
            (13 Dec). A seed whose chain dead-ends before that length raises, it does not return a shorter one."""
        if grammar not in ("iid", "latent", "growing", "ladder"):
            raise ValueError("grammar must be 'iid', 'latent', 'growing' or 'ladder'")
        if growth not in ("compose", "truncate"):
            raise ValueError("growth must be 'compose' or 'truncate'")
        self.rng = random.Random(seed)
        self.seed, self.n_examples, self.n_tests, self.grammar = seed, n_examples, n_tests, grammar
        self.count, self.p_primitive = 0, p_primitive
        self.irreducible, self.depth_cap, self.growth = irreducible, depth_cap, growth
        self.whole = whole
        self.ladder_len = ladder_len or self.LADDER_LEN
        self._table = None
        self.lineages: list = []
        if grammar == "ladder":
            self.lineages = [self._lineage(30_000 + 1_000 * grammar_seed + j) for j in range(max(1, ladder_width))]
        g = random.Random(10_000 + grammar_seed)
        self._grammar_rng = g
        self.routines = [tuple(self._step(g) for _ in range(g.choice([2, 3]))) for _ in range(n_routines)]
        self.weights = [1 / (i + 1) for i in range(n_routines)]   # Zipf: a few routines dominate

    LADDER_LEN = 96
    LADDER_WINDOW = 5           # every run of this many consecutive steps is as short as it looks (depth.FunctionTable)
    LADDER_STALL = 300          # consecutive refused steps before the ladder backs up (a dead end: every extension collapses)
    LADDER_LIVE = 2             # deleting any one step must change the chain's output on this many of the 60 probe inputs

    _LADDER_CACHE: dict = {}    # seed -> lineage: a lineage is a function of its seed alone, so streams and runs in a process share it

    def _lineage(self, seed: int) -> tuple:
        """One ladder: LADDER_LEN steps grown one at a time, every one of which does work (version 2, 13 Dec).
        A step is kept only if
          (1) the last LADDER_WINDOW steps do not collapse into a shorter program (sort.sort, add(1).add(2) ...;
              depth.FunctionTable),
          (2) on 60 fixed random inputs the chain's output is non-empty on 95% and takes at least 12 values (it can
              still be told apart), and no value reaches 2**200 (a long chain of squares would make the evaluation, not
              the search, the cost), and
          (3) deleting ANY ONE step of the extended chain, the new one included, changes the output on at least
              LADDER_LIVE of the 60 inputs. This is what version 1 lacked: its depth label overstated the length of the
              shortest equivalent program by about 1.3x at depth 24 and 2x at depth 96, because a later step (take, a
              dedupe, a sort) can leave an earlier one with nothing to do. Because every prefix is checked when it is
              made, a task of depth d is a chain of d steps none of which can be dropped.
        A chain that reaches a dead end backs up (1 to 4 steps, twice as many after each failure to make progress, up to
        64) and tries again. Deterministic in `seed`, so every stream of a grammar seed shares it."""
        length = self.ladder_len
        key = seed if length == self.LADDER_LEN else (seed, length)    # the default world's cache keys are what they were
        if key in TaskGenerator._LADDER_CACHE:
            return TaskGenerator._LADDER_CACHE[key]
        from .depth import FAST, table
        g = random.Random(seed)
        probes = [[g.randint(0, 9) for _ in range(g.randint(5, 8))] for _ in range(60)]
        tab = table(self.LADDER_WINDOW)
        steps: list = []
        states = [[list(xs)] for xs in probes]          # states[p][i]: input p after the first i steps
        stall, best, back = 0, 0, 4
        for _ in range(400_000):
            if len(steps) >= length:
                TaskGenerator._LADDER_CACHE[key] = out = tuple(steps)
                return out
            if stall >= self.LADDER_STALL:
                k = g.randint(1, min(back, len(steps)))
                del steps[-k:]
                for st in states:
                    del st[-k:]
                stall, back = 0, min(back * 2, 64)
            n, c = len(steps), self._step(g)
            window = tuple((steps + [c])[-self.LADDER_WINDOW:])
            if tab.lower_bound(window) < len(window):
                stall += 1
                continue
            new = [FAST[c.op](st[n], c.k) for st in states]
            if (sum(1 for o in new if o) < 0.95 * len(new) or len(set(map(tuple, new))) < 12
                    or max((abs(v) for o in new for v in o), default=0) >= 2 ** 200):
                stall += 1
                continue
            live = True
            for j in range(n, -1, -1):                    # j = n deletes the new step
                changed = 0
                for st, out in zip(states, new):
                    xs = st[n]
                    if j < n:
                        xs = st[j]
                        for s in steps[j + 1:]:
                            xs = FAST[s.op](xs, s.k)
                        xs = FAST[c.op](xs, c.k)
                    if xs != out:
                        changed += 1
                        if changed >= self.LADDER_LIVE:
                            break
                if changed < self.LADDER_LIVE:
                    live = False
                    break
            if not live:
                stall += 1
                continue
            steps.append(c)
            for st, o in zip(states, new):
                st.append(o)
            stall = 0
            if len(steps) > best:
                best, back = len(steps), 4
        raise RuntimeError(f"no ladder of {length} steps for seed {seed}")

    def grow(self, n: int = 2, max_len: int = 24, tries: int = 64) -> list:
        """Stage 1b (grammar="growing"): add n routines, each a composition a + b of two existing ones, biased to
        the newest (hierarchical: parents must be known to reach the children). Deterministic per
        grammar_seed, so the train, validation and sealed streams grow identically. New routines get the
        highest weight: the world keeps moving to its newest structure.

        Until 9 Dec a child was cut to 6 steps, (a + b)[:6]. Once the newest routines had 6 steps that cut was a
        copy of its parent, so nothing was added: with seed 0 the world stopped growing after cycle 5, and the
        8 Dec "open-ended" run spent cycles 6-20 in a fixed world. Now a child is never truncated. Each try
        draws a new pair (a from the 4 newest routines for the first half of the tries, then from all), and a
        child is kept only if it is new, at most `max_len` steps, and viable: on fixed probe inputs it gives
        non-empty, varied outputs, so it can actually appear in tasks. With max_len 24 the world adds about 2
        routines a cycle for 50+ cycles in every seed checked (12 slowed to ~1 a cycle after 40); routines still
        fit an open-ended run's curriculum (max_depth 32). A child's new structure sits at the junction of its
        parents, so the world deepens: keeping up means reaching deeper."""
        if self.grammar == "ladder":
            return []           # the ladder does not grow: its depth is what the learner has yet to climb
        if self.growth == "truncate":
            return self._grow_truncate(n)
        g, new = self._grammar_rng, []
        for _ in range(n):
            for attempt in range(tries):
                pool = self.routines[-4:] if attempt < tries // 2 else self.routines
                a, b = g.choice(pool), g.choice(self.routines)
                r = a + b
                if len(r) <= max_len and r not in self.routines and viable(r):
                    self.routines.append(r)
                    new.append(r)
                    break
        top = max(self.weights)
        self.weights += [top * 1.5] * len(new)
        return new

    def _grow_truncate(self, n: int = 2, max_len: int = 6) -> list:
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
        if self.grammar == "ladder":
            return self.lineages[self.rng.randrange(len(self.lineages))][:depth]
        # "latent" and "growing" both build tasks from the routines
        if self.whole:
            return self._steps_whole(depth)
        out: list = []
        while len(out) < depth:
            if self.rng.random() < self.p_primitive:
                out.append(self._step())
            else:
                out.extend(self.rng.choices(self.routines, self.weights)[0])
        return tuple(out[:depth])

    def _steps_whole(self, depth: int) -> tuple:
        """Whole-routine task of exactly `depth` steps: draw routines (the same weights as the cut world) among those
        short enough to fit what is left, and a lone primitive with probability p_primitive or when only one step is
        left. A routine is never cut."""
        out: list = []
        while len(out) < depth:
            left = depth - len(out)
            if left == 1 or self.rng.random() < self.p_primitive:
                out.append(self._step())
                continue
            fit = [(r, w) for r, w in zip(self.routines, self.weights) if len(r) <= left]
            if not fit:
                out.append(self._step())
                continue
            out.extend(self.rng.choices([r for r, _ in fit], [w for _, w in fit])[0])
        return tuple(out)

    def _input(self) -> list[int]:
        return [self.rng.randint(0, 9) for _ in range(self.rng.randint(5, 8))]

    MAX_TRIES = 20_000          # draws per task before the world is declared degenerate at that depth
    IRREDUCIBLE_TRIES = 400     # informative draws before an irreducible task is given up for the deepest found

    def task(self, depth: int) -> Task:
        best, informative = None, 0
        for _ in range(self.MAX_TRIES):
            steps = self._steps(depth)
            pairs = [(xs, run_steps(steps, xs)) for xs in (self._input() for _ in range(self.n_examples + self.n_tests))]
            outs = {tuple(o) for _, o in pairs}
            if not (len(outs) > 2 and all(len(o) > 0 for _, o in pairs)):  # informative, non-degenerate
                continue
            if not self.irreducible:
                return self._accept(steps, pairs, depth, {})
            informative += 1
            lb = self.depth_table().lower_bound(steps)
            if best is None or lb > best[0]:
                best = (lb, steps, pairs)
            if lb >= min(depth, self.depth_cap + 1) or informative >= self.IRREDUCIBLE_TRIES:
                lb, steps, pairs = best
                return self._accept(steps, pairs, depth, {"min_depth": lb if lb <= self.depth_cap else None,
                                                          "min_depth_lb": lb})
        raise RuntimeError(f"no informative task of depth {depth} in {self.MAX_TRIES} draws: the world is degenerate")

    def _accept(self, steps, pairs, depth: int, extra: dict) -> Task:
        self.count += 1
        return Task(f"s{self.seed}-{self.count}", steps, pairs[: self.n_examples], pairs[self.n_examples:],
                    {"depth": depth, **extra})

    def depth_table(self):
        if self._table is None:
            from .depth import table
            self._table = table(self.depth_cap)
        return self._table

    def batch(self, depths) -> list[Task]:
        return [self.task(d) for d in depths]
