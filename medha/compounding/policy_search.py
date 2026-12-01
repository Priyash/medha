"""Self-distilled search policy (Literature sweep 2, Lead 1): make reach cheaper as structure deepens.

Amplification margin works (deeper wake search keeps absorption up), but its cost grows with depth. Learned
guidance changes the slope instead of the intercept: CrossBeam / LambdaBeam train a search policy on their
own search, Searchformer bootstraps by keeping the shortest certified trace. Here the policy is the simplest
that can be learned from certified traces: p(next symbol | previous symbol), Laplace-smoothed, refit every
generation on the shortest certified program per task (the ledger). Search is best-first on cumulative
-log p, with state deduplication and a hard evaluation budget, so arms can be compared at equal compute.
"""

from __future__ import annotations

import heapq
import math
from collections import Counter, defaultdict

from .abduction import BoundedSearch, _key


class BigramPolicy:
    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha
        self.counts: dict = defaultdict(Counter)

    def fit(self, programs) -> "BigramPolicy":
        self.counts = defaultdict(Counter)
        for p in programs:
            prev = "<s>"
            for s in p:
                self.counts[prev][s] += 1
                prev = s
        return self

    def cost(self, prev: str, sym: str, n_symbols: int) -> float:
        c = self.counts.get(prev, Counter())
        return -math.log((c[sym] + self.alpha) / (sum(c.values()) + self.alpha * n_symbols))


class UniformPolicy(BigramPolicy):
    def cost(self, prev, sym, n_symbols):
        return math.log(n_symbols)


class GuidedSearch(BoundedSearch):
    """Best-first over symbol sequences up to `depth`, stopping after `budget` symbol applications."""

    def __init__(self, depth: int, budget: int, policy: BigramPolicy):
        super().__init__(depth)
        self.budget, self.policy = budget, policy

    def solve(self, examples, symbols):
        start, goal = _key([x for x, _ in examples]), _key([y for _, y in examples])
        if start == goal:
            return ()
        n, spent, tick = len(symbols), 0, 0
        heap, seen = [(0.0, 0, start, ())], {start}
        while heap and spent < self.budget:
            cost, _, state, prog = heapq.heappop(heap)
            if len(prog) >= self.depth:
                continue
            prev = prog[-1] if prog else "<s>"
            for s in symbols:
                if spent >= self.budget:
                    break
                spent += 1
                out = self._apply(s, state)
                if out is None or out in seen:
                    continue
                if out == goal:
                    return prog + (s.name,)
                seen.add(out)
                tick += 1
                heapq.heappush(heap, (cost + self.policy.cost(prev, s.name, n), tick, out, prog + (s.name,)))
        return None


class SubgoalSearch(GuidedSearch):
    """Sweep-2 Lead 2: library-typed subgoals, longest first (AdaSubS-style, without a learned generator).

    Besides single symbols, the search may take MACRO hops: the most frequent 2-3 symbol sequences in the
    certified programs, tried longest first. A hop reaches an intermediate state k symbols ahead in one
    move (each symbol application is still counted against the budget, and every hop is executed, so it
    is verified exactly). Depth is counted in symbols, so deep targets become a few hops.
    """

    def __init__(self, depth: int, budget: int, policy: BigramPolicy, macros=(), macro_bonus: float = 1.0):
        super().__init__(depth, budget, policy)
        self.macros, self.macro_bonus = [tuple(m) for m in macros], macro_bonus

    @staticmethod
    def frequent(programs, top: int = 12, lengths=(3, 2)) -> list[tuple]:
        c = Counter(tuple(p[i:i + n]) for p in programs for n in lengths for i in range(len(p) - n + 1))
        return [m for m, k in sorted(c.items(), key=lambda kv: (-len(kv[0]), -kv[1])) if k >= 2][:top]

    def solve(self, examples, symbols):
        start, goal = _key([x for x, _ in examples]), _key([y for _, y in examples])
        if start == goal:
            return ()
        by_name = {s.name: s for s in symbols}
        moves = [tuple(by_name[n] for n in m) for m in self.macros if all(n in by_name for n in m)]
        moves += [(s,) for s in symbols]
        n, spent, tick = len(symbols), 0, 0
        heap, seen = [(0.0, 0, start, ())], {start}
        while heap and spent < self.budget:
            cost, _, state, prog = heapq.heappop(heap)
            prev = prog[-1] if prog else "<s>"
            for mv in moves:
                if len(prog) + len(mv) > self.depth or spent + len(mv) > self.budget:
                    continue
                out, c, p = state, cost, prev
                for s in mv:
                    spent += 1
                    out = self._apply(s, out)
                    if out is None:
                        break
                    c += self.policy.cost(p, s.name, n)
                    p = s.name
                if out is None or out in seen:
                    continue
                if len(mv) > 1:
                    c -= self.macro_bonus * (len(mv) - 1)   # longest first
                path = prog + tuple(s.name for s in mv)
                if out == goal:
                    return path
                seen.add(out)
                tick += 1
                heapq.heappush(heap, (c, tick, out, path))
        return None
