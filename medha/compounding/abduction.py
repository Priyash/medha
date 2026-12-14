"""Orphan-driven parent abduction (Literature sweep 2k, Lead 1): attack CAC-R's binding constraint C4.

In a world whose structure is hierarchical (new concepts are built from old ones), a learner that mines
abstractions only from what it SOLVED has an absorbing failure: miss a parent concept, and its children
need search deeper than the budget, so they are never solved, never mined, and the lag compounds
(the CAC-R simulator's decay after about 5 generations).

Abduction inverts it: the unsolved tasks (orphans) become evidence FOR the missing parent. Candidate
parents are short compositions of the current symbols; a candidate is kept only if adding it makes
orphans reachable within the deployed search budget, on orphans held out from the ones that proposed it
(so it cannot overfit), with reuse on >= 2 of them. Everything is checked by execution: no model opinion.
It is the schema principle (McClelland et al. 2020): a child that is a projection onto a known dimension
is learned fast; a missing dimension has to be built, and the children say what it must be.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Symbol:
    name: str
    body: tuple            # base primitive names, fully expanded
    fn: object = field(compare=False, hash=False, repr=False)


def compose(name: str, parts: tuple) -> Symbol:
    fns = [p.fn for p in parts]

    def run(xs):
        for f in fns:
            xs = f(xs)
        return xs

    return Symbol(name, tuple(b for p in parts for b in p.body), run)


def _key(v):
    return tuple(tuple(x) if isinstance(x, list) else x for x in v)


class BoundedSearch:
    """Breadth-first search over symbol sequences up to `depth`, with state deduplication (programs that
    compute the same outputs on the examples are one state). `evals` counts symbol applications: the
    compute currency for matched comparisons."""

    def __init__(self, depth: int = 2):
        self.depth, self.evals = depth, 0
        self.step_evals = 0     # primitive steps run: a macro of n steps is one evaluation but n steps of work

    def _apply(self, sym, state):
        self.evals += 1
        self.step_evals += len(sym.body)
        try:
            return _key([sym.fn(list(x)) for x in state])
        except Exception:  # noqa: BLE001 - a symbol that fails on an input is just not applicable
            return None

    def solve(self, examples, symbols) -> tuple | None:
        start, goal = _key([x for x, _ in examples]), _key([y for _, y in examples])
        if start == goal:
            return ()
        frontier, seen = {start: ()}, {start}
        for _ in range(self.depth):
            nxt = {}
            for state, prog in frontier.items():
                for s in symbols:
                    out = self._apply(s, state)
                    if out is None or out in seen:
                        continue
                    if out == goal:
                        return prog + (s.name,)
                    seen.add(out)
                    nxt[out] = prog + (s.name,)
            frontier = nxt
        return None


@dataclass
class Abduced:
    symbol: Symbol
    unlocked_train: int
    unlocked_heldout: int


class ParentAbductor:
    def __init__(self, depth: int = 2, max_candidates: int = 400, min_heldout: int = 2, seed: int = 0):
        self.depth, self.max_candidates, self.min_heldout = depth, max_candidates, min_heldout
        self.rng, self.evals = random.Random(seed), 0

    def _unlocked(self, cand: Symbol, orphans, symbols) -> int:
        search = BoundedSearch(self.depth)
        n = sum(search.solve(o, symbols + [cand]) is not None for o in orphans)
        self.evals += search.evals
        return n

    def propose(self, orphans, symbols, top: int = 3, prefix: str = "p") -> list[Abduced]:
        """orphans: example sets [(input, output)] of tasks the current symbols cannot solve at `depth`."""
        if len(orphans) < 2 * self.min_heldout:
            return []
        orphans = list(orphans)
        self.rng.shuffle(orphans)
        half = len(orphans) // 2
        train, held = orphans[:half], orphans[half:]
        pairs = list(itertools.product(symbols, repeat=2))
        self.rng.shuffle(pairs)
        scored = []
        for i, (a, b) in enumerate(pairs[: self.max_candidates]):
            cand = compose(f"{prefix}{i}", (a, b))
            n = self._unlocked(cand, train, symbols)
            if n >= 2:
                scored.append((n, cand))
        scored.sort(key=lambda t: -t[0])
        out, used_bodies = [], {s.body for s in symbols}
        for n, cand in scored:
            if cand.body in used_bodies:
                continue
            h = self._unlocked(cand, held, symbols)  # certified on orphans that did not propose it
            if h >= self.min_heldout:
                out.append(Abduced(cand, n, h))
                used_bodies.add(cand.body)
            if len(out) >= top:
                break
        return out
