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
