"""Learning from failures: a task-conditioned search policy trained on hindsight relabels and dreams.

The search's bigram policy p(next symbol | previous symbol) never looks at the task, and it learns only from
solved tasks. But every node the search expands is a verified program for SOME task: the examples' inputs
mapped to that node's outputs. A failed search therefore still yields dozens of correct (task, program) pairs,
and until 9 Dec all of them were thrown away. This module turns them into training data (hindsight relabeling),
together with real certified programs and dreams (programs sampled from the learner's own vocabulary and
executed on random inputs: DreamCoder's fantasies; the simulator's best surviving arm, `fp-c16-tcself`).

    features(state, goal)  binary relations between the current lists and the target lists that hold on every
                           example (sorted? a prefix? doubled? shorter? same multiset? ...), from the simulator's
                           tc_features, plus a bias
    ConditionedPolicy      multinomial logistic regression p(symbol | features), classes added as the library grows
    trajectories(...)      (features, next symbol) training pairs from a program run on example inputs
    ConditionedSearch      GuidedSearch whose cost adds beta * (log marginal(sym) - log p(sym | state, goal)): a symbol
                           the task makes likelier than its base rate gets cheaper. It keeps a sample of expanded
                           nodes for hindsight relabeling when the search fails.
"""

from __future__ import annotations

import heapq
import math
import random
from collections import Counter
from itertools import pairwise

from .abduction import _key
from .depth import run_bounded
from .policy_search import GuidedSearch
from .search_channel import PARAM_SEP, base_name
from .symbolic import parse_step

PREFIX_SEP = "~"       # `macro~j` names the first j steps of a macro: the partial use the search found for free


def _subseq(y, x) -> bool:
    it = iter(x)
    return all(v in it for v in y)


def features(state, goal) -> tuple[int, ...]:
    """Indices of the binary state-goal relations that hold on every example, plus a bias (the last index)."""
    rel = None
    for x, y in zip(state, goal):
        x, y = list(x), list(y)
        lx, ly = len(x), len(y)
        r = [y == x, ly == lx, ly < lx, ly == 0,
             y == sorted(y), x == sorted(x), y == x[::-1], y == sorted(x),
             sorted(y) == sorted(x), set(y) <= set(x), _subseq(y, x), y == x[:ly], y == x[lx - ly:] if ly else True,
             all(v % 2 == 0 for v in y), all(v % 2 == 1 for v in y), all(v % 2 == 0 for v in x),
             all(v % 2 == 1 for v in x),
             bool(y) and min(y) > 0, bool(y) and min(y) > 2, bool(y) and min(y) > 4, bool(y) and min(y) > 6,
             len(set(y)) < ly, len(set(x)) < lx,
             bool(y) and bool(x) and max(y) > max(x), bool(y) and bool(x) and max(y) >= 2 * max(x),
             bool(y) and bool(x) and max(y) >= max(x) ** 2 and max(x) > 1, sum(y) > sum(x),
             all(v % 3 == 0 for v in y),
             bool(y) and all(b >= a for a, b in pairwise(y)),
             ly == 2, ly == 3, ly == 4, lx - ly == 1, lx - ly == 2,
             ly == lx and lx > 0 and len({b - a for a, b in zip(x, y)}) == 1,
             y == [v + 1 for v in x], y == [v + 2 for v in x], y == [v + 3 for v in x], y == [v + 4 for v in x],
             y == [v + 5 for v in x], y == [2 * v for v in x], y == [3 * v for v in x], y == [v * v for v in x],
             y == [sum(x[:i + 1]) for i in range(lx)], y == list(dict.fromkeys(x)),
             y == [v for v in x if v % 2 == 0], y == [v for v in x if v % 2 == 1],
             y == [v for v in x if v > 0], y == [v for v in x if v > 2], y == [v for v in x if v > 4],
             y == [v for v in x if v > 6], y == x[:2], y == x[:3], y == x[:4], y == x[1:], y == x[2:]]
        rel = r if rel is None else [a and b for a, b in zip(rel, r)]
    n = len(rel)
    return tuple(i for i in range(n) if rel[i]) + (n,)


N_FEATURES = features(((1, 2),), ((1, 2),))[-1] + 1


class ConditionedPolicy:
    """p(symbol | features(state, goal)), multinomial logistic regression trained by SGD; classes grow."""

    def __init__(self, names=()):
        self.cls: dict[str, int] = {}
        self.W: list[list[float]] = [[] for _ in range(N_FEATURES)]
        self.log_marg: list[float] = []
        self.count: list[int] = []
        self.trained = False
        self.extend(names)

    def extend(self, names) -> None:
        for n in names:
            if n not in self.cls:
                self.cls[n] = len(self.cls)
                for w in self.W:
                    w.append(0.0)
                self.log_marg.append(0.0)
                self.count.append(0)

    def probs(self, fs) -> list[float]:
        k = len(self.cls)
        z = [0.0] * k
        for f in fs:
            w = self.W[f]
            for j in range(k):
                z[j] += w[j]
        m = max(z) if z else 0.0
        e = [math.exp(v - m) for v in z]
        t = sum(e) or 1.0
        return [v / t for v in e]

    def train(self, data, epochs: int = 3, lr: float = 0.1, l2: float = 1e-4, seed: int = 0) -> None:
        """data: (features, symbol name) pairs; unknown names are added as classes."""
        self.extend(n for _, n in data)
        pairs = [(fs, self.cls[n]) for fs, n in data]
        self.count = [0] * len(self.cls)
        for _, y in pairs:
            self.count[y] += 1
        tot = sum(self.count) + 1e-9 * len(self.count)
        self.log_marg = [math.log((c + 1e-9) / tot) for c in self.count]
        rng = random.Random(seed)
        for _ in range(epochs):
            rng.shuffle(pairs)
            for fs, y in pairs:
                pr = self.probs(fs)
                pr[y] -= 1.0
                for f in fs:
                    w = self.W[f]
                    for j in range(len(w)):
                        w[j] -= lr * (pr[j] + l2 * w[j])
            lr *= 0.5
        self.trained = bool(pairs)

    def adjustment(self, fs, names, min_count: int = 20) -> dict[str, float]:
        """log marginal - log p(name | fs) for every name with enough training examples (others: 0, no opinion).
        Negative = the task makes this symbol likelier than its base rate."""
        if not self.trained:
            return {}
        pr = self.probs(fs)
        out = {}
        for n in names:
            j = self.cls.get(n)
            if j is not None and self.count[j] >= min_count:
                out[n] = self.log_marg[j] - math.log(max(pr[j], 1e-12))
        return out


def trajectories(program, inputs, fns, goal=None) -> list[tuple]:
    """(features(state_i, goal), symbol_{i+1}) for every step of `program` run on `inputs`; `fns`: name -> function.
    goal: the target outputs (default: the program's own final outputs, i.e. the hindsight task)."""
    states = [tuple(tuple(x) for x in inputs)]
    for name in program:
        try:
            states.append(tuple(tuple(fns[name](list(x))) for x in states[-1]))
        except Exception:  # noqa: BLE001 - a program that fails on an input teaches nothing
            return []
    goal = states[-1] if goal is None else tuple(tuple(y) for y in goal)
    if goal == states[0]:
        return []
    return [(features(states[i], goal), name) for i, name in enumerate(program)]


def dreams(n: int, symbols, prior, rng: random.Random, max_len: int = 4, n_inputs: int = 4) -> list[tuple]:
    """Programs of 1..max_len symbols sampled from the learner's own vocabulary and prior (bigram), run on random
    inputs, relabelled as solutions of the tasks they compute."""
    names = [s.name for s in symbols]
    fns = {s.name: s.fn for s in symbols}
    data = []
    for _ in range(n):
        prev, prog = "<s>", []
        for _ in range(rng.randint(1, max_len)):
            weights = [math.exp(-prior.cost(prev, nm, len(names))) for nm in names]
            prev = rng.choices(names, weights)[0]
            prog.append(prev)
        inputs = [[rng.randint(0, 9) for _ in range(rng.randint(5, 8))] for _ in range(n_inputs)]
        data += trajectories(prog, inputs, fns)
    return data


class ConditionedSearch(GuidedSearch):
    """Best-first search costed by the bigram prior plus the conditioned policy's adjustment for the task."""

    def __init__(self, depth: int, budget: int, policy, conditioned: ConditionedPolicy, beta: float = 1.0,
                 keep: int = 24):
        super().__init__(depth, budget, policy)
        self.conditioned, self.beta, self.keep = conditioned, beta, keep
        self.expanded: list[tuple] = []     # (program, state) of expanded nodes: hindsight data if the search fails

    def solve(self, examples, symbols):
        start, goal = _key([x for x, _ in examples]), _key([y for _, y in examples])
        if start == goal:
            return ()
        names = [s.name for s in symbols]
        n, spent, tick = len(symbols), 0, 0
        heap, seen = [(0.0, 0, start, ())], {start}
        while heap and spent < self.budget:
            cost, _, state, prog = heapq.heappop(heap)
            if prog and len(self.expanded) < self.keep:
                self.expanded.append((prog, state))
            if len(prog) >= self.depth:
                continue
            prev = prog[-1] if prog else "<s>"
            adj = self.conditioned.adjustment(features(state, goal), names)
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
                step = self.policy.cost(prev, s.name, n) + self.beta * adj.get(s.name, 0.0)
                heapq.heappush(heap, (cost + max(step, 0.0), tick, out, prog + (s.name,)))
        return None


class TopKSearch(ConditionedSearch):
    """Best-first search that tries only the k cheapest symbols at each node, instead of all of them.

    Every symbol the library gains is one more application at every node the search expands, so a fixed budget buys
    fewer expansions as the library grows (the utility problem of explanation-based learning). Here a node's children
    are ranked first, by the bigram prior plus, once the conditioned policy is trained, its adjustment for the task
    (cheaper = the task makes the symbol likelier), and only the best k are applied. A symbol the policy has no data
    on (a new macro, a rare primitive) is always applied, so nothing is starved before it has been seen. The ranking
    is not free: `fee` evaluations per symbol scored are charged against the budget and counted. Before the policy
    knows anything every symbol is novel, so the early search is the exhaustive one."""

    def __init__(self, depth: int, budget: int, policy, conditioned: ConditionedPolicy | None, k: int = 12,
                 fee: float = 0.1, beta: float = 1.0, keep: int = 24, prefix: bool = False, finish: bool = False,
                 newest_first: bool = False):
        super().__init__(depth, budget, policy, conditioned, beta, keep)
        self.k, self.fee, self.prefix, self.finish, self.newest_first = k, fee, prefix, finish, newest_first

    def _finish(self, state, goal, prims):
        """'A routine, then one step': is the goal one primitive away from the state a routine (a macro) just reached?

        Without this, the child of a macro waits in the queue behind every cheaper node, and what a task that is one step past a
        routine costs grows with the square of the library (research/UNBOUNDED.md section 13). Here every primitive is tried on the
        FIRST example only (a 1/E share of an application each, charged as one lump), and the survivors on all of them (one evaluation
        each, through `_apply`). Nothing is free: a library of n macros costs n x (that lump + 1) evaluations, in place of n squared.
        Returns the name of the primitive that finishes the task, or None."""
        charge = max(1, round(len(prims) / max(len(state), 1)))
        self.evals += charge
        self.step_evals += charge
        x0, y0 = state[0], goal[0]
        for s in prims:
            try:
                if tuple(s.fn(list(x0))) != y0:
                    continue
            except Exception:  # noqa: BLE001 - a primitive that fails on an input is just not applicable
                continue
            if self._apply(s, state) == goal:
                return s.name
        return None

    def _apply_prefix(self, sym, state, goal):
        """Apply a macro and look at every state on the way. Returns (outputs, j): j > 0 if the first j steps of the macro
        (j < its length) already give the goal. The states are computed anyway, so this costs one evaluation like any
        other application: the same steps run, and only equality tests are added."""
        self.evals += 1
        self.step_evals += len(sym.body)
        try:
            steps = [parse_step(n) for n in sym.body]
            cur = [list(x) for x in state]
            for j, st in enumerate(steps, 1):
                cur = [run_bounded((st,), xs) for xs in cur]
                if j < len(steps) and tuple(tuple(x) for x in cur) == goal:
                    return None, j
            return _key(cur), 0
        except Exception:  # noqa: BLE001 - a macro that fails on an input is just not applicable
            return None, 0

    def solve(self, examples, symbols):
        start, goal = _key([x for x, _ in examples]), _key([y for _, y in examples])
        if start == goal:
            return ()
        names = [s.name for s in symbols]
        n, spent, tick = len(symbols), 0, 0
        cond = self.conditioned if self.conditioned is not None and self.conditioned.trained else None
        known = None if cond is not None else {s for c in self.policy.counts.values() for s in c}
        alpha = self.policy.alpha
        # routines with parameters (search_channel.add_template): the policy scores a version `tpl@i` as its template `tpl`,
        # and naming its constants costs log(versions); with no template every name is its own and nothing changes
        pol, pcost, n_pol = names, [0.0] * n, n
        if any(PARAM_SEP in nm for nm in names):
            pol = [base_name(nm) for nm in names]
            versions = Counter(p for nm, p in zip(names, pol) if PARAM_SEP in nm)
            pcost = [math.log(versions[p]) if PARAM_SEP in nm else 0.0 for nm, p in zip(names, pol)]
            n_pol = len(set(pol))
        prims = [s for s in symbols if len(s.body) == 1 and s.body[0] == s.name] if self.finish else ()
        heap, seen = [(0.0, 0, start, ())], {start}
        while heap and spent < self.budget:
            cost, _, state, prog = heapq.heappop(heap)
            if prog and len(self.expanded) < self.keep:
                self.expanded.append((prog, state))
            if len(prog) >= self.depth:
                continue
            prev = (base_name(prog[-1]) if pol is not names else prog[-1]) if prog else "<s>"
            c = self.policy.counts.get(prev) or {}
            total = sum(c.values()) + alpha * n_pol
            steps = [-math.log((c.get(nm, 0) + alpha) / total) + pc for nm, pc in zip(pol, pcost)]
            if cond is not None:
                adj = cond.adjustment(features(state, goal), pol)
                steps = [st + self.beta * adj.get(nm, 0.0) for st, nm in zip(steps, pol)]
                novel = [i for i, nm in enumerate(pol) if nm not in adj]
            else:
                novel = [i for i, nm in enumerate(pol) if nm not in known]
            if self.k < n:
                order = sorted(range(n), key=steps.__getitem__)
                # newest_first: the symbols the policy has no data on are applied newest macro first (the library lists them
                # oldest first), so with `finish` the routine a task most likely extends is tried before the budget runs out
                chosen = list(dict.fromkeys(order[:self.k] + (novel[::-1] if self.newest_first else novel)))
            else:
                chosen = list(range(n))
            if len(chosen) < n:             # the ranking only costs anything once it has pruned something
                charge = round(self.fee * n)
                spent += charge
                self.evals += charge
            for i in chosen:
                if spent >= self.budget:
                    break
                spent += 1
                if self.prefix and len(symbols[i].body) > 1:
                    out, cut = self._apply_prefix(symbols[i], state, goal)
                    if cut:
                        return prog + (f"{names[i]}{PREFIX_SEP}{cut}",)
                else:
                    out = self._apply(symbols[i], state)
                if out is None or out in seen:
                    continue
                if out == goal:
                    return prog + (names[i],)
                if self.finish and not prog and len(symbols[i].body) > 1 and spent < self.budget:
                    before = self.evals
                    done = self._finish(out, goal, prims)
                    spent += self.evals - before
                    if done is not None:
                        return prog + (names[i], done)
                seen.add(out)
                tick += 1
                heapq.heappush(heap, (cost + max(steps[i], 0.0), tick, out, prog + (names[i],)))
        return None
