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

    def fit(self, programs, decay: float | None = None) -> "BigramPolicy":
        """decay: weight the k-th most recent program by decay**k (smooth recency instead of a hard window)."""
        self.counts = defaultdict(Counter)
        programs = list(programs)
        n = len(programs)
        for i, p in enumerate(programs):
            w = 1.0 if decay is None else decay ** (n - 1 - i)
            prev = "<s>"
            for s in p:
                self.counts[prev][s] += w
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


class LevinPolicy(BigramPolicy):
    """Sweep-3 Lead 1: a context (bigram) policy trained on the Levin-tree-search LOSS rather than by
    counting. LTS expands at most d(n*)/pi(n*) nodes before reaching solution n* (Orseau et al. 2018), and
    that bound is a trainable loss (Orseau & Lelis 2021), convex for context models (Orseau et al. 2023):

        L(theta) = sum_tasks  len(p) * exp(-log pi_theta(p))      p = a certified program

    Unlike cross-entropy (every program weighs the same), it puts its effort on the programs the policy
    currently finds hardest, which is what search cost depends on. An epsilon-mixture with uniform keeps
    every symbol reachable (the LTS guarantee needs pi > 0 everywhere, including new library symbols).
    """

    def __init__(self, epsilon: float = 0.05, steps: int = 200, lr: float = 0.1):
        super().__init__()
        self.epsilon, self.steps, self.lr = epsilon, steps, lr
        self.logp: dict = {}

    def fit(self, programs) -> "LevinPolicy":
        import torch

        programs = [tuple(p) for p in programs if p]
        self.logp = {}
        if not programs:
            return self
        ctx = sorted({"<s>"} | {s for p in programs for s in p[:-1]})
        syms = sorted({s for p in programs for s in p})
        ci, si = {c: i for i, c in enumerate(ctx)}, {s: i for i, s in enumerate(syms)}
        theta = torch.zeros(len(ctx), len(syms), requires_grad=True)
        idx = [([ci[a] for a in ("<s>",) + p[:-1]], [si[b] for b in p]) for p in programs]
        opt = torch.optim.Adam([theta], lr=self.lr)
        for _ in range(self.steps):
            logp = theta.log_softmax(-1)
            # log of the LTS bound, summed stably: logsumexp over tasks of log(len) - log pi(p)
            terms = torch.stack([torch.log(torch.tensor(float(len(b)))) - logp[a, b].sum() for a, b in idx])
            loss = torch.logsumexp(terms, 0)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            lp = theta.log_softmax(-1)
        self.logp = {(c, s): float(lp[ci[c], si[s]]) for c in ctx for s in syms}
        return self

    def cost(self, prev: str, sym: str, n_symbols: int) -> float:
        p = math.exp(self.logp.get((prev, sym), float("-inf"))) if (prev, sym) in self.logp else 0.0
        return -math.log((1 - self.epsilon) * p + self.epsilon / n_symbols)


class LevinSearch(GuidedSearch):
    """Best-first on the LTS priority log(depth) - log pi(path) (Orseau et al. 2018)."""

    def solve(self, examples, symbols):
        start, goal = _key([x for x, _ in examples]), _key([y for _, y in examples])
        if start == goal:
            return ()
        n, spent, tick = len(symbols), 0, 0
        heap, seen = [(0.0, 0, start, (), 0.0)], {start}
        while heap and spent < self.budget:
            _, _, state, prog, nlogp = heapq.heappop(heap)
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
                c = nlogp + self.policy.cost(prev, s.name, n)
                heapq.heappush(heap, (math.log(len(prog) + 2) + c, tick, out, prog + (s.name,), c))
        return None


def state_features(state, goal) -> list[float]:
    """Cheap features of how far a state (outputs on the examples) is from the goal outputs."""
    f = [0.0] * 6
    n = max(1, len(goal))
    for s, g in zip(state, goal):
        s, g = list(s) if isinstance(s, tuple) else s, list(g) if isinstance(g, tuple) else g
        if not isinstance(s, list) or not isinstance(g, list):
            continue
        f[0] += float(s == g)
        f[1] += float(sorted(s) == sorted(g))
        f[2] += float(set(s) == set(g))
        f[3] += abs(len(s) - len(g)) / (1 + len(g))
        f[4] += sum(a == b for a, b in zip(s, g)) / (1 + max(len(s), len(g)))
        f[5] += float(bool(s) and bool(g) and (s[0] == g[0] or s[-1] == g[-1]))
    return [x / n for x in f] + [1.0]


class ValueHead:
    """Sweep-4 Lead 4: predicts the remaining program length from (state, goal) features, fitted by ridge
    regression on the intermediate states of certified programs (expert-iteration refits). Like the proof-size
    objective of Polu et al., it is trained only on verified outcomes."""

    def __init__(self, ridge: float = 1.0):
        self.ridge, self.w = ridge, None

    def fit(self, examples_programs, run) -> "ValueHead":
        """examples_programs: [(examples, program)] certified; run(symbol_name, xs) -> xs."""
        import torch
        X, y = [], []
        for examples, prog in examples_programs:
            goal = _key([o for _, o in examples])
            state = [list(x) for x, _ in examples]
            for i in range(len(prog) + 1):
                X.append(state_features(_key(state), goal))
                y.append(len(prog) - i)
                if i < len(prog):
                    try:
                        state = [run(prog[i], s) for s in state]
                    except Exception:  # noqa: BLE001
                        break
        if len(X) < 8:
            self.w = None
            return self
        X, y = torch.tensor(X, dtype=torch.float64), torch.tensor(y, dtype=torch.float64)
        self.w = torch.linalg.solve(X.T @ X + self.ridge * torch.eye(X.shape[1], dtype=torch.float64), X.T @ y).tolist()
        return self

    def __call__(self, state, goal) -> float:
        if self.w is None:
            return 0.0
        return max(0.0, float(sum(a * b for a, b in zip(state_features(state, goal), self.w))))


class ValueGuidedSearch(GuidedSearch):
    """Best-first on policy cost + lam * predicted remaining length (prior x value, PHS-style)."""

    def __init__(self, depth, budget, policy, value: ValueHead, lam: float = 1.0):
        super().__init__(depth, budget, policy)
        self.value, self.lam = value, lam

    def solve(self, examples, symbols):
        start, goal = _key([x for x, _ in examples]), _key([y for _, y in examples])
        if start == goal:
            return ()
        n, spent, tick = len(symbols), 0, 0
        heap, seen = [(0.0, 0, start, (), 0.0)], {start}
        while heap and spent < self.budget:
            _, _, state, prog, g = heapq.heappop(heap)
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
                c = g + self.policy.cost(prev, s.name, n)
                heapq.heappush(heap, (c + self.lam * self.value(out, goal), tick, out, prog + (s.name,), c))
        return None
