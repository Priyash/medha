"""CAC-at-scale simulator: where does compounding work, and does self-discovery compound?

A fully executable stand-in for the CAC-G loop (reports/CAC at scale.md), with no LLM. Every stage is real:

    amplify    best-first program search under a fixed budget, guided by a prior (the "weights")
    abstract   mine chunks from verified solutions; admit only if the validation stream gets cheaper at equal or
               better solve rate with the larger vocabulary (compute-matched by construction)
    compile    refit the prior on all verified solutions so far (accumulate, never replace), with a gate
    grow       raise the prior's context order (0 -> 1 -> 2) at generation boundaries
    discover   self-play with no tasks: execute every canonical program of length L on reachable states, find
               behavioural equivalences, forbid the non-canonical forms (shortlex rewriting keeps search complete)

Two worlds:
    iid        CAC Stage 1's generator (medha.compounding.dsl.TaskGenerator): steps drawn independently
    grammar    a growing hidden concept grammar (Stage 1b): one new concept per cycle, built from primitives AND
               earlier concepts, reused with Zipf frequency

Cost unit = one primitive step applied to the 4 example inputs (hidden-test checks cost 2). Unsolved = budget.

    python3 -I research/cac_scale_sim.py --seeds 0 1 2 --out results/cac_scale_sim
    python3 -I research/cac_scale_sim.py --quick        # small smoke run
"""

from __future__ import annotations

import argparse
import heapq
import itertools
import json
import math
import random
import resource
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from medha.compounding.dsl import PRIMITIVES, TaskGenerator  # noqa: E402

# ----------------------------------------------------------------------------------------------- primitives

STEP_NAMES: list[str] = []
STEP_FNS = []


def _mk(op: str, k):
    if op == "add":
        return lambda xs: tuple(x + k for x in xs)
    if op == "mul":
        return lambda xs: tuple(x * k for x in xs)
    if op == "square":
        return lambda xs: tuple(x * x for x in xs)
    if op == "keep_even":
        return lambda xs: tuple(x for x in xs if x % 2 == 0)
    if op == "keep_odd":
        return lambda xs: tuple(x for x in xs if x % 2 == 1)
    if op == "keep_gt":
        return lambda xs: tuple(x for x in xs if x > k)
    if op == "reverse":
        return lambda xs: xs[::-1]
    if op == "sort":
        return lambda xs: tuple(sorted(xs))
    if op == "take":
        return lambda xs: xs[:k]
    if op == "drop":
        return lambda xs: xs[k:]
    if op == "cumsum":
        return lambda xs: tuple(itertools.accumulate(xs))
    if op == "dedupe":
        return lambda xs: tuple(dict.fromkeys(xs))
    raise KeyError(op)


for _op in sorted(PRIMITIVES):
    for _k in PRIMITIVES[_op][0]:
        STEP_NAMES.append(_op if _k is None else f"{_op}({_k})")
        STEP_FNS.append(_mk(_op, _k))
N_STEPS = len(STEP_FNS)
STEP_INDEX = {n: i for i, n in enumerate(STEP_NAMES)}


def run(seq, xs):
    for s in seq:
        xs = STEP_FNS[s](xs)
    return xs


def run_many(seq, xss):
    return tuple(run(seq, xs) for xs in xss)


# ----------------------------------------------------------------------------------------------- tasks / worlds

@dataclass
class Task:
    steps: tuple                 # hidden program, base step indices
    ex_in: tuple
    ex_out: tuple
    te_in: tuple
    te_out: tuple


def _informative(steps, rng, n_ex=4, n_te=8):
    for _ in range(50):
        ins = [tuple(rng.randint(0, 9) for _ in range(rng.randint(5, 8))) for _ in range(n_ex + n_te)]
        outs = [run(steps, x) for x in ins]
        if len(set(outs)) > 2 and all(len(o) > 0 for o in outs):
            return Task(tuple(steps), tuple(ins[:n_ex]), tuple(outs[:n_ex]), tuple(ins[n_ex:]), tuple(outs[n_ex:]))
    return None


class IIDWorld:
    """CAC Stage 1's own generator: steps i.i.d. (op uniform, then parameter)."""

    def __init__(self, seed: int):
        self.seed = seed
        self.gens = {}

    def stream(self, name: str, cycle: int, n: int, depths) -> list[Task]:
        key = (name, cycle)
        g = TaskGenerator(10_000 * self.seed + 100 * cycle + {"train": 1, "val": 2, "sealed": 3, "gate": 4}[name])
        out = []
        for i in range(n):
            t = g.task(depths[i % len(depths)])
            steps = tuple(STEP_INDEX[str(s)] for s in t.steps)
            out.append(Task(steps, tuple(tuple(x) for x, _ in t.examples), tuple(tuple(y) for _, y in t.examples),
                            tuple(tuple(x) for x, _ in t.tests), tuple(tuple(y) for _, y in t.tests)))
        self.gens[key] = g
        return out

    def oracle(self, cycle):
        return None


class GrammarWorld:
    """A growing hidden concept grammar: concepts are compositions of primitives and earlier concepts."""

    def __init__(self, seed: int, n0: int = 3, p_existing: float = 0.6, max_len: int = 4, zipf: float = 1.0,
                 p_concept: float = 0.75, max_task_len: int = 8, n_concepts: int = 64, len_every: int | None = None):
        self.seed, self.max_len, self.zipf, self.p_concept, self.max_task_len = seed, max_len, zipf, p_concept, max_task_len
        self.len_every = len_every       # "deep" world: the concept length cap grows by one every len_every concepts
        rng = random.Random(7_000 + seed)
        self.concepts: list[tuple] = []
        while len(self.concepts) < n_concepts:      # sequential: the first 64 do not depend on n_concepts
            cap = max_len + (len(self.concepts) // len_every if len_every else 0)
            parts = []
            for _ in range(2):
                if self.concepts and rng.random() < p_existing:
                    parts.append(rng.choice(self.concepts))
                else:
                    parts.append((rng.randrange(N_STEPS),))
            c = parts[0] + parts[1]
            if len(c) <= cap and c not in self.concepts and len(set(c)) > 1:
                self.concepts.append(c)
        self.n0 = n0

    def available(self, cycle: int) -> list[tuple]:
        return self.concepts[: self.n0 + cycle]

    def task_len(self, cycle: int) -> int:
        """Longest task (in base steps). Fixed in the plain grammar world; in the deep world it grows with the
        longest available concept, so tasks lengthen without bound and primitive-only reach falls off."""
        if not self.len_every:
            return self.max_task_len
        return max(self.max_task_len, max(len(c) for c in self.available(cycle)) + 4)

    def element_probs(self, cycle: int):
        cs = self.available(cycle)
        # newest concepts are the most popular: the world keeps presenting new structure
        w = [1.0 / (r + 1) ** self.zipf for r in range(len(cs))]
        z = sum(w)
        probs = {c: self.p_concept * wi / z for c, wi in zip(reversed(cs), w)}
        for s in range(N_STEPS):
            probs[(s,)] = probs.get((s,), 0.0) + (1 - self.p_concept) / N_STEPS
        return probs

    def stream(self, name: str, cycle: int, n: int, depths=None) -> list[Task]:
        rng = random.Random(10_000 * self.seed + 100 * cycle + {"train": 1, "val": 2, "sealed": 3, "gate": 4}[name])
        probs = self.element_probs(cycle)
        elems, weights = list(probs), list(probs.values())
        out = []
        while len(out) < n:
            k = rng.choice((2, 3))
            steps = tuple(itertools.chain.from_iterable(rng.choices(elems, weights)[0] for _ in range(k)))
            if len(steps) > self.task_len(cycle):
                continue
            t = _informative(steps, rng)
            if t:
                out.append(t)
        return out

    def oracle(self, cycle):
        return self.element_probs(cycle)


# ----------------------------------------------------------------------------------------------- the prior ("weights")

class Prior:
    """Interpolated Markov model over tokens. order = context length (growth raises it). Uniform if unfitted."""

    def __init__(self, n_tokens: int, order: int = 0, alpha: float = 1.0, mix: float = 0.0):
        self.n, self.order, self.alpha, self.mix = n_tokens, order, alpha, mix
        self.counts: dict[tuple, Counter] = defaultdict(Counter)
        self.tot: Counter = Counter()
        self.fitted = False
        self._cache: dict = {}

    def fit(self, seqs: list[list[int]]):
        for seq in seqs:
            hist = [-1] * self.order
            for t in seq:
                for o in range(self.order + 1):
                    ctx = tuple(hist[len(hist) - o:]) if o else ()
                    self.counts[ctx][t] += 1
                    self.tot[ctx] += 1
                hist.append(t)
        self.fitted = bool(seqs)
        self._cache.clear()
        return self

    def nlp(self, ctx: tuple, t: int) -> float:
        key = (ctx, t)
        v = self._cache.get(key)
        if v is None:
            p = 1.0 / self.n
            if self.fitted:
                for o in range(0, self.order + 1):
                    c = ctx[len(ctx) - o:] if o else ()
                    if o and len(c) < o:
                        break
                    tot = self.tot.get(c, 0)
                    p = (self.counts[c][t] + self.alpha * p) / (tot + self.alpha) if tot else p
            v = -math.log((1 - self.mix) * p + self.mix / self.n)
            self._cache[key] = v
        return v


class OraclePrior:
    def __init__(self, tokens, probs):
        z = sum(probs.get(t, 1e-6) for t in tokens)
        self.v = [-math.log(probs.get(t, 1e-6) / z) for t in tokens]
        self.order = 0

    def nlp(self, ctx, t):
        return self.v[t]


# ----------------------------------------------------------------------------------------------- the solver

@dataclass
class Attempt:
    solved: bool
    cost: int
    seq: tuple = ()
    tokens: tuple = ()
    extra: tuple = ()        # further verified base programs for the same task (diverse wake solutions; mining only)
    near: tuple = ()         # on failure: the first program that fit the examples but failed the hidden tests


class Solver:
    # diverse solutions (wake only): after the first verified solution keep searching for up to n_extra more distinct
    # base programs, while total units stay within div_mult x the units spent to find the first one
    n_extra: int = 0
    div_mult: float = 2.0

    def __init__(self, library: list[tuple], prior, forbidden: frozenset, max_pat: int, budget: int, max_len: int = 6,
                 noise: tuple | None = None, salt: int = 0):
        self.tokens = [(i,) for i in range(N_STEPS)] + list(library)
        self.prior, self.forbidden, self.max_pat = prior, forbidden, max_pat
        self.budget, self.max_len = budget, max_len
        self.noise, self.salt = noise, salt     # noise = (trap rate, random false-positive rate): learning-time only

    def _found(self, st: dict, units: int, base: tuple, toks: tuple) -> bool:
        """Record a verified solution in diverse mode; True when the search should stop. A verified solution is a
        leaf: any extension that still matches only appends steps that are the identity on the examples."""
        if st["first"] is None:
            st["first"] = (base, toks)
            st["seen"].add(base)
            st["cap"] = min(self.budget, self.div_mult * units)
            return False
        if base not in st["seen"]:
            st["seen"].add(base)
            st["extra"].append(base)
        return len(st["extra"]) >= self.n_extra

    def _false_positive(self, task: Task, near_miss=None):
        """A noisy verifier on a task the search failed. Trap tasks (rate tau, a property of the task) always yield
        the same wrong program: a systematic error that re-checking cannot catch. Otherwise, with rate eps per call,
        a random wrong program is accepted: an unsystematic error."""
        tau, eps, nm = (tuple(self.noise) + (0.0,))[:3]
        key = hash((task.ex_in, task.ex_out))
        r_task = random.Random(key)
        if near_miss is not None and nm and random.Random(key + 7).random() < nm:
            return Attempt(True, self.budget, near_miss[0], near_miss[1])   # same task -> same decision: systematic
        if r_task.random() < tau:
            rng = r_task
        else:
            rng = random.Random(key * 31 + self.salt + 1)
            if rng.random() >= eps:
                return None
        seq = tuple(rng.randrange(N_STEPS) for _ in range(rng.randint(2, 5)))
        return Attempt(True, self.budget, seq, seq)

    def _ok(self, base: tuple, run: int) -> bool:
        """Discovered rules apply only to windows made entirely of primitive steps (the trailing primitive run).
        Admitted library abstractions are exempt macros, so canonicalisation never splits or blocks them."""
        if not self.forbidden or run < 2:
            return True
        n = len(base)
        for L in range(2, min(self.max_pat, run) + 1):
            if base[n - L:] in self.forbidden:
                return False
        return True

    def solve(self, task: Task) -> Attempt:
        order = self.prior.order
        cnt = itertools.count()
        heap = [(0.0, next(cnt), (), (), task.ex_in, None, 0)]
        units = 0
        near_miss = None
        st = {"first": None, "seen": set(), "extra": [], "cap": self.budget}
        while heap and units < st["cap"]:
            c, _, toks, base, parent_out, tid, run = heapq.heappop(heap)
            if tid is not None:
                tok = self.tokens[tid]
                outs = parent_out
                for s in tok:
                    f = STEP_FNS[s]
                    outs = tuple(f(x) for x in outs)
                units += len(tok)
                if outs == task.ex_out:
                    units += 2
                    if run_many(base, task.te_in) == task.te_out:
                        if not self.n_extra:
                            return Attempt(True, units, base, toks)
                        if self._found(st, units, base, toks):
                            break
                        continue
                    if near_miss is None:
                        near_miss = (base, toks)
            else:
                outs = parent_out
            if len(base) >= self.max_len:
                continue
            ctx = toks[-order:] if order else ()
            for j, tok in enumerate(self.tokens):
                nb = base + tok
                nrun = run + 1 if j < N_STEPS else 0
                if len(nb) > self.max_len or not self._ok(nb, nrun):
                    continue
                heapq.heappush(heap, (c + self.prior.nlp(ctx, j), next(cnt), toks + (j,), nb, outs, j, nrun))
        if st["first"] is not None:
            return Attempt(True, units, st["first"][0], st["first"][1], tuple(st["extra"]))
        if self.noise:
            fp = self._false_positive(task, near_miss)
            if fp:
                return fp
        return Attempt(False, self.budget, near=near_miss[0] if near_miss else ())


# ----------------------------------------------------------------------------------------------- task-conditioned policy
# v16: the prior above never looks at the task. This one does: p(next step | current outputs, goal outputs), a
# multinomial logistic model over the 23 primitive steps on binary relations between the state and the goal. It
# is trained only on DREAMS (random programs executed on random inputs: exact by construction, no world data), so
# it is a property of the learner's executor, not of the world. In search it adds, to each child's cost,
# beta * (log q(s) - log p(s | state, goal)) for the child's first step s (q = the dream marginal). Its evaluation
# is charged `feat_units` units per expansion (default 23: as much as executing every primitive child).

def _subseq(y, x):
    it = iter(x)
    return all(v in it for v in y)


def tc_features(state, goal) -> list[int]:
    """Indices of the binary state-goal relations that hold on every example, plus a bias (last index)."""
    rel = None
    for x, y in zip(state, goal):
        x, y = list(x), list(y)
        lx, ly = len(x), len(y)
        r = [y == x, ly == lx, ly < lx, ly == 0,
             y == sorted(y), x == sorted(x), y == x[::-1], y == sorted(x),
             sorted(y) == sorted(x), set(y) <= set(x), _subseq(y, x), y == x[:ly], y == x[lx - ly:] if ly else True,
             all(v % 2 == 0 for v in y), all(v % 2 == 1 for v in y), all(v % 2 == 0 for v in x), all(v % 2 == 1 for v in x),
             bool(y) and min(y) > 0, bool(y) and min(y) > 2, bool(y) and min(y) > 4, bool(y) and min(y) > 6,
             len(set(y)) < ly, len(set(x)) < lx,
             bool(y) and bool(x) and max(y) > max(x), bool(y) and bool(x) and max(y) >= 2 * max(x),
             bool(y) and bool(x) and max(y) >= max(x) ** 2 and max(x) > 1, sum(y) > sum(x),
             all(v % 3 == 0 for v in y),
             bool(y) and all(b >= a for a, b in zip(y, y[1:])),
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
    return [i for i in range(n) if rel[i]] + [n]


N_TC_FEAT = tc_features(((1, 2),), ((1, 2),))[-1] + 1


class StepPolicy:
    """p(step | tc_features(state, goal)): multinomial logistic regression trained by SGD on dream trajectories."""

    def __init__(self, n_feat: int = N_TC_FEAT, n_out: int = N_STEPS):
        self.W = [[0.0] * n_out for _ in range(n_feat)]
        self.n_out = n_out
        self.log_marg = [-math.log(n_out)] * n_out
        self.cls = {(i,): i for i in range(N_STEPS)}      # token (tuple of steps) -> output class
        self.count = [0] * n_out                           # training examples per class in the last fit

    def extend(self, tokens) -> "StepPolicy":
        """Add an output class for each new library token (zero weights: warm start for the old classes)."""
        for t in tokens:
            if t not in self.cls:
                self.cls[t] = self.n_out
                self.n_out += 1
                for w in self.W:
                    w.append(0.0)
                self.log_marg.append(-math.log(self.n_out))
                self.count.append(0)
        return self

    def reclass(self, keep_tokens) -> "StepPolicy":
        """Bounded capacity: output classes only for the primitives and `keep_tokens`. Columns of kept classes are
        warm-started, new ones start at zero, every other class is dropped (its token then scores and dreams as its
        first step)."""
        cls = {(i,): i for i in range(N_STEPS)}
        for t in keep_tokens:
            cls.setdefault(t, len(cls))
        n = len(cls)
        src = [self.cls.get(t) for t in sorted(cls, key=cls.get)]
        self.W = [[w[o] if o is not None else 0.0 for o in src] for w in self.W]
        self.log_marg = [self.log_marg[o] if o is not None else -math.log(n) for o in src]
        self.count = [self.count[o] if o is not None else 0 for o in src]
        self.cls, self.n_out = cls, n
        return self

    def snapshot(self):
        return ([w[:] for w in self.W], self.n_out, self.log_marg[:], dict(self.cls), self.count[:])

    def restore(self, snap) -> None:
        W, self.n_out, lm, cls, cnt = snap
        self.W, self.log_marg, self.cls, self.count = [w[:] for w in W], lm[:], dict(cls), cnt[:]

    def token_class(self, tok, min_count: int = 20, neutral: bool = False) -> int:
        """Class used to SCORE a token: its own once it has enough training examples (an unseen class has an
        uncalibrated probability), else its first step's - or, with neutral=True, none (-1: no adjustment), since
        a multi-step token's first step alone is not evidence about the whole token."""
        c = self.cls.get(tok)
        if c is not None and self.count[c] >= min_count:
            return c
        return -1 if neutral and len(tok) > 1 else tok[0]

    def probs(self, fs):
        z = [0.0] * self.n_out
        for f in fs:
            w = self.W[f]
            for k in range(self.n_out):
                z[k] += w[k]
        m = max(z)
        e = [math.exp(v - m) for v in z]
        t = sum(e)
        return [v / t for v in e]

    def train(self, data, epochs: int = 3, lr: float = 0.1, l2: float = 1e-4, seed: int = 0, incremental: bool = False,
              only: int | None = None):
        """incremental: a small top-up batch (e.g. dreaming one candidate in) adds to the class counts and the
        marginal instead of replacing them - a small batch would otherwise leave every absent class with a ~0
        marginal and so a huge spurious bonus."""
        rng = random.Random(seed)
        if not incremental:
            self.count = [0] * self.n_out
        for _, y in data:
            self.count[y] += 1
        marg = [c + 1e-9 for c in self.count]
        z = sum(marg)
        self.log_marg = [math.log(m / z) for m in marg]
        # compute charged for training, in units (a unit ~ one primitive step on 4 inputs ~ 32 element operations):
        # each SGD example touches (active features x classes) weights twice (forward and update)
        self.train_units = sum(2 * len(fs) * self.n_out for fs, _ in data) * epochs / 32
        for _ in range(epochs):
            rng.shuffle(data)
            for fs, y in data:
                pr = self.probs(fs)
                pr[y] -= 1.0
                for f in fs:
                    w = self.W[f]
                    if only is not None:                   # fit one class's weights; every other class frozen
                        w[only] -= lr * (pr[only] + l2 * w[only])
                        continue
                    for k in range(self.n_out):
                        w[k] -= lr * (pr[k] + l2 * w[k])
            lr *= 0.5
        if only is not None:
            self.train_units = sum(2 * len(fs) * self.n_out for fs, _ in data) * epochs / 32
            # calibrate: a class fitted only on its own (forced) dreams gets as marginal its mean predicted probability
            # on that batch, so its log-ratio is zero on average and positive only where the state favours it
            mp = sum(self.probs(fs)[only] for fs, _ in data) / max(1, len(data))
            self.log_marg[only] = math.log(max(mp, 1e-12))
        return self


def library_dreams(n_programs: int, rng: random.Random, library: list, prior, policy: "StepPolicy",
                   max_len: int = 8, force: int | None = None):
    """Dreams from the learner's OWN knowledge: 2-3 tokens sampled from its prior over primitives + library,
    executed on random inputs; labels are token classes (a macro is predicted as a whole). Returns (data, units)."""
    toks = [(i,) for i in range(N_STEPS)] + list(library)
    order = getattr(prior, "order", 0)
    data, kept, units, tries = [], 0, 0, 0
    while kept < n_programs and tries < 20 * n_programs:
        tries += 1
        seq, ctx = [], ()
        k = rng.choice((2, 3))
        at = rng.randrange(k) if force is not None else -1
        for i in range(k):
            if i == at:
                j = force                                   # dream the candidate in: it appears at a random position
            else:
                w = [math.exp(-prior.nlp(ctx[-order:] if order else (), j)) for j in range(len(toks))]
                j = rng.choices(range(len(toks)), w)[0]
            seq.append(j)
            ctx = ctx + (j,)
        steps = [st for j in seq for st in toks[j]]
        if len(steps) > max_len:
            continue
        t = None
        for _ in range(20):
            ins = [tuple(rng.randint(0, 9) for _ in range(rng.randint(5, 8))) for _ in range(12)]
            outs = [run(steps, x) for x in ins]
            units += len(steps) * 3
            if len(set(outs)) > 2 and all(len(o) > 0 for o in outs):
                t = Task(tuple(steps), tuple(ins[:4]), tuple(outs[:4]), tuple(ins[4:]), tuple(outs[4:]))
                break
        if t is None:
            continue
        kept += 1
        state = t.ex_in
        for j in seq:
            data.append((tc_features(state, t.ex_out), policy.cls.get(toks[j], toks[j][0])))   # unclassed: 1st step
            for st in toks[j]:
                state = tuple(STEP_FNS[st](x) for x in state)
                units += 1
    return data, units


def dream_trajectories(n_programs: int, rng: random.Random, max_len: int = 8, sampler=None):
    """(tc_features(state_i, goal), next step) along dreamed programs; returns (data, units). sampler(rng) -> steps
    (default: uniform random primitives, length 1..max_len). Units = every step executed while dreaming."""
    data, kept, units = [], 0, 0
    while kept < n_programs:
        steps = sampler(rng) if sampler else [rng.randrange(N_STEPS) for _ in range(rng.randint(1, max_len))]
        if not steps:
            continue
        t = None
        for _ in range(50):
            ins = [tuple(rng.randint(0, 9) for _ in range(rng.randint(5, 8))) for _ in range(12)]
            outs = [run(steps, x) for x in ins]
            units += len(steps) * 3                     # 12 inputs = 3 units (a unit is 4 inputs)
            if len(set(outs)) > 2 and all(len(o) > 0 for o in outs):
                t = Task(tuple(steps), tuple(ins[:4]), tuple(outs[:4]), tuple(ins[4:]), tuple(outs[4:]))
                break
        if t is None:
            continue
        kept += 1
        state = t.ex_in
        for st in steps:
            data.append((tc_features(state, t.ex_out), st))
            state = tuple(STEP_FNS[st](x) for x in state)
            units += 1
    return data, units


class TCSolver(Solver):
    """Solver with the task-conditioned term added to every child's cost (otherwise identical to Solver.solve)."""

    def __init__(self, library, prior, forbidden, max_pat, budget, max_len=6, noise=None, salt=0, *,
                 policy: StepPolicy, beta: float = 1.0, feat_units: int = 23, neutral: bool = False):
        super().__init__(library, prior, forbidden, max_pat, budget, max_len, noise, salt)
        self.policy, self.beta, self.feat_units = policy, beta, feat_units
        self.tc_cls = [policy.token_class(t, neutral=neutral) for t in self.tokens]

    def solve(self, task: Task) -> Attempt:
        order = self.prior.order
        cnt = itertools.count()
        heap = [(0.0, next(cnt), (), (), task.ex_in, None, 0)]
        units = 0
        near_miss = None
        lq, beta = self.policy.log_marg, self.beta
        st = {"first": None, "seen": set(), "extra": [], "cap": self.budget}
        while heap and units < st["cap"]:
            c, _, toks, base, parent_out, tid, run_ = heapq.heappop(heap)
            if tid is not None:
                tok = self.tokens[tid]
                outs = parent_out
                for s in tok:
                    f = STEP_FNS[s]
                    outs = tuple(f(x) for x in outs)
                units += len(tok)
                if outs == task.ex_out:
                    units += 2
                    if run_many(base, task.te_in) == task.te_out:
                        if not self.n_extra:
                            return Attempt(True, units, base, toks)
                        if self._found(st, units, base, toks):
                            break
                        continue
                    if near_miss is None:
                        near_miss = (base, toks)
            else:
                outs = parent_out
            if len(base) >= self.max_len:
                continue
            units += self.feat_units
            pr = self.policy.probs(tc_features(outs, task.ex_out))
            adj = [beta * (lq[k] - math.log(pr[k] if pr[k] > 1e-12 else 1e-12)) for k in range(len(pr))] + [0.0]
            ctx = toks[-order:] if order else ()
            for j, tok in enumerate(self.tokens):
                nb = base + tok
                nrun = run_ + 1 if j < N_STEPS else 0
                if len(nb) > self.max_len or not self._ok(nb, nrun):
                    continue
                heapq.heappush(heap, (c + self.prior.nlp(ctx, j) + adj[self.tc_cls[j]], next(cnt), toks + (j,), nb,
                                      outs, j, nrun))
        if st["first"] is not None:
            return Attempt(True, units, st["first"][0], st["first"][1], tuple(st["extra"]))
        if self.noise:
            fp = self._false_positive(task, near_miss)
            if fp:
                return fp
        return Attempt(False, self.budget, near=near_miss[0] if near_miss else ())


# ----------------------------------------------------------------------------------------------- self-discovery

def reachable_probes(rng: random.Random, n: int) -> tuple:
    out = []
    while len(out) < n:
        xs = tuple(rng.randint(0, 9) for _ in range(rng.randint(5, 8)))
        for _ in range(rng.choice((0, 0, 1, 2))):
            xs = STEP_FNS[rng.randrange(N_STEPS)](xs)
        out.append(xs)
    return tuple(out)


class Discovery:
    """Behavioural-equivalence discovery by execution (self-play, no tasks). Grows one length per generation."""

    def __init__(self, seed: int, n_probes: int = 32, n_confirm: int = 512, scale_confirm: bool = False):
        rng = random.Random(55_000 + seed)
        self.probes = reachable_probes(rng, n_probes)
        self.n_confirm, self.scale_confirm = n_confirm, scale_confirm
        pool = n_confirm * (8 if scale_confirm else 1)
        self.confirm = reachable_probes(random.Random(77_000 + seed), pool) if n_confirm else ()
        self.level_patterns: dict = defaultdict(set)
        self.frozen = False
        self.fresh = reachable_probes(random.Random(66_000 + seed), 1000)
        self.owners: dict = {tuple(self.probes): [()]}        # cheap signature -> canonical programs with it
        self.owner_of: dict = {}                              # forbidden pattern -> the canonical program it equals
        self._conf: dict = {}
        self.frontier: dict = {(): tuple(self.probes)}        # canonical programs of the current length -> outputs
        self.length = 0
        self.forbidden: set = set()
        self.units = 0
        self.canonical_counts = {0: 1}

    def n_conf(self, L: int) -> int:
        """Confirmation states for level L: fixed, or doubled per level beyond 4 (false positives grow with depth)."""
        if not self.scale_confirm:
            return self.n_confirm
        return min(len(self.confirm), self.n_confirm * 2 ** max(0, L - 4))

    def revert_level(self, L: int):
        """Drop every rule found at level L (exact rollback) and stop growing."""
        for pat in self.level_patterns.pop(L, set()):
            self.forbidden.discard(pat)
            self.owner_of.pop(pat, None)
        self.length = L - 1
        self.frozen = True
        self.frontier = {}

    def _confirm_outs(self, prog):
        v = self._conf.get(prog)
        if v is None:
            v = run_many(prog, self.confirm)
            self._conf[prog] = v
            self.units += len(self.confirm) * max(len(prog), 1) / 4
        return v

    def grow(self):
        """Enumerate canonical(L) x steps in shortlex order. Same behaviour as an earlier program on the cheap
        probes AND on the confirmation probes -> forbidden. Cheap-only collisions become new canonical programs."""
        nxt = {}
        for prog in sorted(self.frontier):                     # shortlex within the same length
            outs = self.frontier[prog]
            for s in range(N_STEPS):
                cand = prog + (s,)
                if any(cand[len(cand) - L:] in self.forbidden for L in range(2, len(cand))):
                    continue                                   # a proper suffix is already non-canonical
                f = STEP_FNS[s]
                new = tuple(f(x) for x in outs)
                self.units += len(self.probes) / 4
                group = self.owners.get(new)
                match = None
                if group:
                    if not self.confirm:
                        match = group[0]
                    else:
                        n = self.n_conf(len(cand))
                        co = run_many(cand, self.confirm[:n])      # transient: only owners are cached
                        self.units += n * len(cand) / 4
                        match = next((o for o in group if self._confirm_outs(o)[:n] == co), None)
                if match is not None:
                    self.forbidden.add(cand)
                    self.owner_of[cand] = match
                    self.level_patterns[len(cand)].add(cand)
                else:
                    self.owners.setdefault(new, []).append(cand)
                    nxt[cand] = new
        self.frontier = nxt
        self.length += 1
        self.canonical_counts[self.length] = len(nxt)
        return self

    def false_rules(self) -> float:
        """Share of forbidden patterns whose claimed equivalence fails on 1000 fresh reachable states."""
        if not self.forbidden:
            return 0.0
        bad, cache = 0, {}
        for pat, owner in self.owner_of.items():
            b = cache.get(owner)
            if b is None:
                b = cache[owner] = run_many(owner, self.fresh)
            bad += run_many(pat, self.fresh) != b
        return bad / len(self.forbidden)


# ----------------------------------------------------------------------------------------------- one run of one arm

ARMS = {
    #            library compile grow   discover oracle
    "base":     (False,  False,  False, False,   False),
    "exit":     (False,  True,   True,  False,   False),
    "lib":      (True,   False,  False, False,   False),
    "cacg-nogrow": (True, True,  False, False,   False),
    "cacg":     (True,   True,   True,  False,   False),
    "disc":     (False,  False,  False, True,    False),
    "full":     (True,   True,   True,  True,    False),
    "oracle":   (False,  False,  False, False,   True),
    # mechanism fixes found from the v2 failures (see research_notes/CAC at scale/simulation_results.md)
    "cacg+":    (True,   True,   True,  False,   False),
    "disc-gated": (False, False, False, True,    False),
    "full-gated": (True, True,   True,  True,    False),
    # v4: where is the gap to the oracle, and does an amplification margin / recency compile close it?
    "orclib":   (False,  True,   False, False,   False),   # true concepts as library (no lag), learned prior
    "orclib-lag1": (False, True, False, False,   False),   # same, one cycle behind the world
    "amp4":     (True,   True,   True,  False,   False),   # cacg+ with 4x wake (amplify) budget
    "cacg+rec": (True,   True,   True,  False,   False),   # cacg+ with prior fitted on recent cycles only
    "amp4-rec": (True,   True,   True,  False,   False),
    # v5: unstructured-domain proxy. Learning-time verifier with false positives; sealed stays exact
    "noisy":    (True,   True,   True,  False,   False),   # cacg+ under a noisy verifier
    "noisy-agree": (True, True,  True,  False,   False),   # + accept only if an independent re-solve agrees
    # v4b: with the true library, which compile fix recovers the oracle's prior?
    "orclib-rec": (False, True,  False, False,   False),
    "orclib-amp4": (False, True, False, False,   False),
    "orclib-amp4-rec": (False, True, False, False,  False),
    # v6: explicit exploration mass in the prior; realistic (near-miss, systematic) verifier noise; diverse agreement
    "cacg+smooth": (True, True,  True,  False,   False),
    "amp4-rec-smooth": (True, True, True, False,   False),
    "orclib-amp4-rec-smooth": (False, True, False, False, False),
    "best-nm":  (True,   True,   True,  False,   False),   # amp4-rec-smooth under near-miss + trap noise
    "best-nm-agree": (True, True, True, False,   False),   # + re-solve with the same prior must agree
    "best-nm-diverse": (True, True, True, False,  False),  # + re-solve with a different (uniform) prior must agree
    # v7: the integrated method over a long horizon
    "cacg-r":   (True,   True,   True,  True,    False),   # amplify 4x + recency + reach floor + gated discovery (2% margin)
    # v7b: noise tolerance of the best learner, and how much external audit restores it
    "best-t20": (True,   True,   True,  False,   False),
    "best-t40": (True,   True,   True,  False,   False),
    "best-t40-audit25": (True, True, True, False,  False),
    # v8: recency in abstraction too (mine candidates from the last 4 cycles' solutions)
    "amp4-rec-smooth-mw": (True, True, True, False, False),
    "cacg-r2":  (True,   True,   True,  True,    False),
    # v9: amortised discovery gate
    "cacg-r3":  (True,   True,   True,  True,    False),
    "trace-mw": (True,   True,   True,  False,   False),   # amp4-rec-smooth-mw with full absorption trace
    # v10: behavioural mining (fingerprint-merged candidates)
    "amp4-rec-smooth-fp": (True, True, True, False, False),
    "cacg-r5":  (True,   True,   True,  True,    False),
    "trace-fp": (True,   True,   True,  False,   False),
    "fp-c16":   (True,   True,   True,  False,   False),   # absorption capacity sweep
    "fp-c32":   (True,   True,   True,  False,   False),
    "cacg-r6":  (True,   True,   True,  True,    False),   # v12: best-guess integrated CAC-R
    "fp-c16-nogrow": (True, True, False, False,  False),   # v13: is growth-on-a-short-window the late-decline cause?
    "cacg-r7":  (True,   True,   False, True,    False),   # cacg-r6 without growth
    # v14: frontier-targeted amplification (spend the extra wake budget on failed tasks only)
    "fp-c16-front": (True, True, True,  False,   False),
    "fp-c32-front": (True, True, True,  False,   False),
    "fp-c16-amp11": (True, True, True,  False,   False),   # compute-matched control for fp-c16-front (uniform 11x wake)
    # v15: anticipatory composition
    "fp-c16-comp": (True, True, True,   False,   False),
    "fp-c16-amp11-comp": (True, True, True, False, False),
    "fp-c16-comp-noadd": (True, True, True, False, False),   # control: promote compositions, discard the screen's solutions
    # v16: task-conditioned (dream-trained) search policy
    "fp-c16-tc": (True, True, True,  False,   False),
    "oracle-tc": (False, False, False, False,  True),
    "fp-c16-tcself": (True, True, True, False,  False),   # + the policy co-evolves with the library (library dreams)
    "fp-c16-tcn": (True, True, True,  False,   False),   # tc, multi-step tokens without a trained class unadjusted
    "fp-c16-tcunif": (True, True, True, False,  False),   # control for tcself: retrain on as many UNIFORM dreams
    "fp-c16-tcself-pa": (True, True, True, False, False),  # tcself + admission gated by plain search
    "fp-c16-tcself-di": (True, True, True, False, False),  # tcself + each candidate dreamed in before its gate
    "fp-c16-tcself-pg": (True, True, True, False, False),  # tcself + persistence gate (recurring structure, no harm)
    "trace-tcself": (True, True, True, False,  False),       # fp-c16-tcself with a per-task wake trace (diagnosis)
    "fp-c16-tcself-ps": (True, True, True, False, False),  # tcself, 48 candidates with a 4-task pre-screen
    "fp-c16-tcself-ps-dv": (True, True, True, False, False),   # -ps + up to 3 diverse wake solutions per task (2x)
    "fp-c16-tcself-ps-dv4": (True, True, True, False, False),  # same within 4x the first solution's units
    "fp-c16-tcself-ps-dvr": (True, True, True, False, False),  # diverse extras may only reinforce existing groups
    "fp-c16-tcself-ps-cap24": (True, True, True, False, False),  # -ps with policy classes for <= 24 library tokens
    "fp-c16-tcself-ps-hm": (True, True, True, False, False),     # -ps + hierarchical mining (macros of macros)
    # near-miss mining under an exact verifier (from the v21 finding that near-miss noise helped fp-c16)
    "fp-c16-nmm": (True, True, True, False, False),          # near misses of failed wake tasks feed mining only
    # v25: MDL lexicon selection (joint corpus compression) + a no-harm gate, with hierarchical mining
    "fp-c16-tcself-mdl": (True, True, True, False, False),
    "fp-c16-tcself-mdlu": (True, True, True, False, False),  # ablation: MDL selection, old usage gate
    "fp-c16-mdl": (True, True, True, False, False),          # MDL without recognition
    "fp-c16-tcself-mdls": (True, True, True, False, False),  # MDL selection + stratified (importance-sampled) gate
    "fp-c16-tcself-mdls-cap24": (True, True, True, False, False),  # + policy classes for <= 24 library tokens
    "fp-c16-tcself-mdls-nm": (True, True, True, False, False),     # the stratified gate under the noisy verifier
    "trace-mdls": (True, True, True, False, False),                 # fp-c16-tcself-mdls with a per-task wake trace
    "fp-c16-tcself-mdlsc": (True, True, True, False, False),        # mdls + commutation closure (version-space MDL)
    "fp-c16-mdlc": (True, True, True, False, False),                # fp-c16-mdl + commutation closure
    "fp-c16-nma": (True, True, True, False, False),          # ... mining and the prior fit
    "fp-c16-tcself-ps-nmm": (True, True, True, False, False),
    "fp-c16-tcself-ps-nma": (True, True, True, False, False),
    # noisy learning-time verifier (near-miss + 10% traps; sealed stays exact): the unstructured-domain proxy
    "fp-c16-nm": (True, True, True, False, False),
    "fp-c16-tcself-nm": (True, True, True, False, False),
    "fp-c16-tcself-ps-nm": (True, True, True, False, False),
    "fp-c16-tcself-ps-dv-nm": (True, True, True, False, False),
    "fp-c16-pg": (True, True, True,  False,   False),        # the persistence gate without recognition (control)
    "oracle-tcself": (False, False, False, False, True),  # the upper bound with a co-evolving policy (true concepts)
    "oracle-tcn": (False, False, False, False,  True),
    "fp-c16-tcselfn": (True, True, True, False,  False),
    "disc-amort": (False, False, False, True,    False),
}
NM = (0.1, 0.0, 1.0)      # near-miss noise: accept the first example-fitting program that fails the hidden tests; 10% traps
ABSORB = {"lib_candidates": 8, "min_count": 2, "lib_max": 48, "turnover": 4}
ARM_OPTS = {
    "cacg+": {**ABSORB},
    "disc-gated": {"disc_gate": True, "scale_confirm": True},
    "full-gated": {**ABSORB, "disc_gate": True, "scale_confirm": True},
    "orclib": {"oracle_lib_lag": 0},
    "orclib-lag1": {"oracle_lib_lag": 1},
    "amp4": {**ABSORB, "wake_mult": 4},
    "cacg+rec": {**ABSORB, "fit_window": 4},
    "amp4-rec": {**ABSORB, "wake_mult": 4, "fit_window": 4},
    "noisy": {**ABSORB, "noise": (0.1, 0.3)},
    "noisy-agree": {**ABSORB, "noise": (0.1, 0.3), "agree": True},
    "orclib-rec": {"oracle_lib_lag": 0, "fit_window": 4},
    "orclib-amp4": {"oracle_lib_lag": 0, "wake_mult": 4},
    "orclib-amp4-rec": {"oracle_lib_lag": 0, "wake_mult": 4, "fit_window": 4},
    "cacg+smooth": {**ABSORB, "smooth": 0.3},
    "amp4-rec-smooth-mw": {**ABSORB, "wake_mult": 4, "fit_window": 4, "smooth": 0.3, "mine_window": 4},
    "cacg-r2": {**ABSORB, "wake_mult": 4, "fit_window": 4, "smooth": 0.3, "disc_gate": True, "scale_confirm": True,
                "disc_margin": 0.02, "mine_window": 4},
    "cacg-r3": {**ABSORB, "wake_mult": 4, "fit_window": 4, "smooth": 0.3, "disc_gate": True, "scale_confirm": True,
                "disc_amortised": True, "mine_window": 4},
    "amp4-rec-smooth-fp": {**ABSORB, "wake_mult": 4, "fit_window": 4, "smooth": 0.3, "mine_window": 4, "fp_mine": True},
    "cacg-r5": {**ABSORB, "wake_mult": 4, "fit_window": 4, "smooth": 0.3, "disc_gate": True, "scale_confirm": True,
                "disc_amortised": True, "mine_window": 4, "fp_mine": True},
    "cacg-r6": {**ABSORB, "lib_candidates": 16, "lib_max": 96, "wake_mult": 4, "fit_window": 4, "smooth": 0.3,
                "mine_window": 4, "fp_mine": True, "disc_gate": True, "scale_confirm": True},
    "fp-c16-front": {**ABSORB, "lib_candidates": 16, "lib_max": 96, "frontier_mult": 16, "fit_window": 4, "smooth": 0.3,
                     "mine_window": 4, "fp_mine": True},
    "fp-c32-front": {**ABSORB, "lib_candidates": 32, "lib_max": 96, "frontier_mult": 16, "fit_window": 4, "smooth": 0.3,
                     "mine_window": 4, "fp_mine": True},
    "fp-c16-comp": {**ABSORB, "lib_candidates": 16, "lib_max": 96, "wake_mult": 4, "fit_window": 4, "smooth": 0.3,
                    "mine_window": 4, "fp_mine": True, "compose": 48},
    "fp-c16-amp11-comp": {**ABSORB, "lib_candidates": 16, "lib_max": 96, "wake_mult": 11, "fit_window": 4, "smooth": 0.3,
                          "mine_window": 4, "fp_mine": True, "compose": 48},
    "fp-c16-tc": {**ABSORB, "lib_candidates": 16, "lib_max": 96, "wake_mult": 4, "fit_window": 4, "smooth": 0.3,
                  "mine_window": 4, "fp_mine": True, "tc": True},
    "oracle-tc": {"tc": True},
    "fp-c16-tcself-ps": {**ABSORB, "lib_candidates": 48, "lib_max": 96, "wake_mult": 4, "fit_window": 4, "smooth": 0.3,
                         "mine_window": 4, "fp_mine": True, "tc": True, "tc_self": 3000, "prescreen": 4},
    "fp-c16-tcself-ps-dv": {**ABSORB, "lib_candidates": 48, "lib_max": 96, "wake_mult": 4, "fit_window": 4,
                            "smooth": 0.3, "mine_window": 4, "fp_mine": True, "tc": True, "tc_self": 3000,
                            "prescreen": 4, "diverse": 3, "div_mult": 2.0},
    "fp-c16-tcself-ps-dv4": {**ABSORB, "lib_candidates": 48, "lib_max": 96, "wake_mult": 4, "fit_window": 4,
                             "smooth": 0.3, "mine_window": 4, "fp_mine": True, "tc": True, "tc_self": 3000,
                             "prescreen": 4, "diverse": 3, "div_mult": 4.0},
    "fp-c16-tcself-ps-dvr": {**ABSORB, "lib_candidates": 48, "lib_max": 96, "wake_mult": 4, "fit_window": 4,
                             "smooth": 0.3, "mine_window": 4, "fp_mine": True, "tc": True, "tc_self": 3000,
                             "prescreen": 4, "diverse": 3, "div_mult": 2.0, "div_reinforce": True},
    "fp-c16-tcself-ps-cap24": {**ABSORB, "lib_candidates": 48, "lib_max": 96, "wake_mult": 4, "fit_window": 4,
                               "smooth": 0.3, "mine_window": 4, "fp_mine": True, "tc": True, "tc_self": 3000,
                               "prescreen": 4, "tc_cap": 24},
    "fp-c16-tcself-ps-hm": {**ABSORB, "lib_candidates": 48, "lib_max": 96, "wake_mult": 4, "fit_window": 4,
                            "smooth": 0.3, "mine_window": 4, "fp_mine": True, "tc": True, "tc_self": 3000,
                            "prescreen": 4, "hier_mine": True},
    "fp-c16-tcself-mdl": {**ABSORB, "lib_candidates": 16, "lib_max": 96, "wake_mult": 4, "fit_window": 4,
                          "smooth": 0.3, "mine_window": 4, "fp_mine": True, "tc": True, "tc_self": 3000,
                          "hier_mine": True, "mdl": True, "mdl_pool": 64, "mdl_gate": 0.05},
    "fp-c16-tcself-mdlu": {**ABSORB, "lib_candidates": 16, "lib_max": 96, "wake_mult": 4, "fit_window": 4,
                           "smooth": 0.3, "mine_window": 4, "fp_mine": True, "tc": True, "tc_self": 3000,
                           "hier_mine": True, "mdl": True, "mdl_pool": 64},
    "fp-c16-tcself-mdls": {**ABSORB, "lib_candidates": 16, "lib_max": 96, "wake_mult": 4, "fit_window": 4,
                           "smooth": 0.3, "mine_window": 4, "fp_mine": True, "tc": True, "tc_self": 3000,
                           "hier_mine": True, "mdl": True, "mdl_pool": 64, "sgate": 3},
    "fp-c16-tcself-mdls-cap24": {**ABSORB, "lib_candidates": 16, "lib_max": 96, "wake_mult": 4, "fit_window": 4,
                                 "smooth": 0.3, "mine_window": 4, "fp_mine": True, "tc": True, "tc_self": 3000,
                                 "hier_mine": True, "mdl": True, "mdl_pool": 64, "sgate": 3, "tc_cap": 24},
    "fp-c16-tcself-mdls-nm": {**ABSORB, "lib_candidates": 16, "lib_max": 96, "wake_mult": 4, "fit_window": 4,
                              "smooth": 0.3, "mine_window": 4, "fp_mine": True, "tc": True, "tc_self": 3000,
                              "hier_mine": True, "mdl": True, "mdl_pool": 64, "sgate": 3, "noise": NM},
    "trace-mdls": {**ABSORB, "lib_candidates": 16, "lib_max": 96, "wake_mult": 4, "fit_window": 4, "smooth": 0.3,
                   "mine_window": 4, "fp_mine": True, "tc": True, "tc_self": 3000, "hier_mine": True, "mdl": True,
                   "mdl_pool": 64, "sgate": 3, "trace": True},
    "fp-c16-tcself-mdlsc": {**ABSORB, "lib_candidates": 16, "lib_max": 96, "wake_mult": 4, "fit_window": 4,
                            "smooth": 0.3, "mine_window": 4, "fp_mine": True, "tc": True, "tc_self": 3000,
                            "hier_mine": True, "mdl": True, "mdl_pool": 128, "sgate": 3, "mdl_comm": 8},
    "fp-c16-mdlc": {**ABSORB, "lib_candidates": 16, "lib_max": 96, "wake_mult": 4, "fit_window": 4, "smooth": 0.3,
                    "mine_window": 4, "fp_mine": True, "hier_mine": True, "mdl": True, "mdl_pool": 128,
                    "mdl_gate": 0.05, "mdl_comm": 8},
    "fp-c16-mdl": {**ABSORB, "lib_candidates": 16, "lib_max": 96, "wake_mult": 4, "fit_window": 4, "smooth": 0.3,
                   "mine_window": 4, "fp_mine": True, "hier_mine": True, "mdl": True, "mdl_pool": 64, "mdl_gate": 0.05},
    "fp-c16-nmm": {**ABSORB, "lib_candidates": 16, "lib_max": 96, "wake_mult": 4, "fit_window": 4, "smooth": 0.3,
                   "mine_window": 4, "fp_mine": True, "nm_mine": "mine"},
    "fp-c16-nma": {**ABSORB, "lib_candidates": 16, "lib_max": 96, "wake_mult": 4, "fit_window": 4, "smooth": 0.3,
                   "mine_window": 4, "fp_mine": True, "nm_mine": "all"},
    "fp-c16-tcself-ps-nmm": {**ABSORB, "lib_candidates": 48, "lib_max": 96, "wake_mult": 4, "fit_window": 4,
                             "smooth": 0.3, "mine_window": 4, "fp_mine": True, "tc": True, "tc_self": 3000,
                             "prescreen": 4, "nm_mine": "mine"},
    "fp-c16-tcself-ps-nma": {**ABSORB, "lib_candidates": 48, "lib_max": 96, "wake_mult": 4, "fit_window": 4,
                             "smooth": 0.3, "mine_window": 4, "fp_mine": True, "tc": True, "tc_self": 3000,
                             "prescreen": 4, "nm_mine": "all"},
    "fp-c16-nm": {**ABSORB, "lib_candidates": 16, "lib_max": 96, "wake_mult": 4, "fit_window": 4, "smooth": 0.3,
                  "mine_window": 4, "fp_mine": True, "noise": NM},
    "fp-c16-tcself-nm": {**ABSORB, "lib_candidates": 16, "lib_max": 96, "wake_mult": 4, "fit_window": 4, "smooth": 0.3,
                         "mine_window": 4, "fp_mine": True, "tc": True, "tc_self": 3000, "noise": NM},
    "fp-c16-tcself-ps-nm": {**ABSORB, "lib_candidates": 48, "lib_max": 96, "wake_mult": 4, "fit_window": 4,
                            "smooth": 0.3, "mine_window": 4, "fp_mine": True, "tc": True, "tc_self": 3000,
                            "prescreen": 4, "noise": NM},
    "fp-c16-tcself-ps-dv-nm": {**ABSORB, "lib_candidates": 48, "lib_max": 96, "wake_mult": 4, "fit_window": 4,
                               "smooth": 0.3, "mine_window": 4, "fp_mine": True, "tc": True, "tc_self": 3000,
                               "prescreen": 4, "diverse": 3, "div_mult": 2.0, "noise": NM},
    "trace-tcself": {**ABSORB, "lib_candidates": 16, "lib_max": 96, "wake_mult": 4, "fit_window": 4, "smooth": 0.3,
                     "mine_window": 4, "fp_mine": True, "tc": True, "tc_self": 3000, "trace": True},
    "fp-c16-tcself-pg": {**ABSORB, "lib_candidates": 16, "lib_max": 96, "wake_mult": 4, "fit_window": 4, "smooth": 0.3,
                         "mine_window": 4, "fp_mine": True, "tc": True, "tc_self": 3000, "persist_gate": 4},
    "fp-c16-pg": {**ABSORB, "lib_candidates": 16, "lib_max": 96, "wake_mult": 4, "fit_window": 4, "smooth": 0.3,
                  "mine_window": 4, "fp_mine": True, "persist_gate": 4},
    "fp-c16-tcself-di": {**ABSORB, "lib_candidates": 16, "lib_max": 96, "wake_mult": 4, "fit_window": 4, "smooth": 0.3,
                         "mine_window": 4, "fp_mine": True, "tc": True, "tc_self": 3000, "tc_dream_in": 40},
    "fp-c16-tcself-pa": {**ABSORB, "lib_candidates": 16, "lib_max": 96, "wake_mult": 4, "fit_window": 4, "smooth": 0.3,
                         "mine_window": 4, "fp_mine": True, "tc": True, "tc_self": 3000, "tc_admit_plain": True},
    "fp-c16-tcunif": {**ABSORB, "lib_candidates": 16, "lib_max": 96, "wake_mult": 4, "fit_window": 4, "smooth": 0.3,
                      "mine_window": 4, "fp_mine": True, "tc": True, "tc_self": 3000, "tc_self_uniform": True},
    "oracle-tcself": {"tc": True, "tc_self": 3000},
    "fp-c16-tcn": {**ABSORB, "lib_candidates": 16, "lib_max": 96, "wake_mult": 4, "fit_window": 4, "smooth": 0.3,
                   "mine_window": 4, "fp_mine": True, "tc": True, "tc_neutral": True},
    "oracle-tcn": {"tc": True, "tc_neutral": True},
    "fp-c16-tcselfn": {**ABSORB, "lib_candidates": 16, "lib_max": 96, "wake_mult": 4, "fit_window": 4, "smooth": 0.3,
                       "mine_window": 4, "fp_mine": True, "tc": True, "tc_self": 3000, "tc_neutral": True},
    "fp-c16-tcself": {**ABSORB, "lib_candidates": 16, "lib_max": 96, "wake_mult": 4, "fit_window": 4, "smooth": 0.3,
                      "mine_window": 4, "fp_mine": True, "tc": True, "tc_self": 3000},
    "fp-c16-comp-noadd": {**ABSORB, "lib_candidates": 16, "lib_max": 96, "wake_mult": 4, "fit_window": 4, "smooth": 0.3,
                          "mine_window": 4, "fp_mine": True, "compose": 48, "compose_add": False},
    "fp-c16-amp11": {**ABSORB, "lib_candidates": 16, "lib_max": 96, "wake_mult": 11, "fit_window": 4, "smooth": 0.3,
                     "mine_window": 4, "fp_mine": True},
    "fp-c16-nogrow": {**ABSORB, "lib_candidates": 16, "lib_max": 96, "wake_mult": 4, "fit_window": 4, "smooth": 0.3,
                      "mine_window": 4, "fp_mine": True},
    "cacg-r7": {**ABSORB, "lib_candidates": 16, "lib_max": 96, "wake_mult": 4, "fit_window": 4, "smooth": 0.3,
                "mine_window": 4, "fp_mine": True, "disc_gate": True, "scale_confirm": True},
    "fp-c16": {**ABSORB, "lib_candidates": 16, "lib_max": 96, "wake_mult": 4, "fit_window": 4, "smooth": 0.3,
               "mine_window": 4, "fp_mine": True},
    "fp-c32": {**ABSORB, "lib_candidates": 32, "lib_max": 96, "wake_mult": 4, "fit_window": 4, "smooth": 0.3,
               "mine_window": 4, "fp_mine": True},
    "trace-fp": {**ABSORB, "wake_mult": 4, "fit_window": 4, "smooth": 0.3, "mine_window": 4, "fp_mine": True,
                 "trace": True},
    "trace-mw": {**ABSORB, "wake_mult": 4, "fit_window": 4, "smooth": 0.3, "mine_window": 4, "trace": True},
    "disc-amort": {"disc_gate": True, "scale_confirm": True, "disc_amortised": True},
    "best-t20": {**ABSORB, "wake_mult": 4, "fit_window": 4, "smooth": 0.3, "noise": (0.2, 0.0, 1.0)},
    "best-t40": {**ABSORB, "wake_mult": 4, "fit_window": 4, "smooth": 0.3, "noise": (0.4, 0.0, 1.0)},
    "best-t40-audit25": {**ABSORB, "wake_mult": 4, "fit_window": 4, "smooth": 0.3, "noise": (0.4, 0.0, 1.0),
                         "audit": 0.25},
    "cacg-r": {**ABSORB, "wake_mult": 4, "fit_window": 4, "smooth": 0.3, "disc_gate": True, "scale_confirm": True,
               "disc_margin": 0.02},
    "amp4-rec-smooth": {**ABSORB, "wake_mult": 4, "fit_window": 4, "smooth": 0.3},
    "orclib-amp4-rec-smooth": {"oracle_lib_lag": 0, "wake_mult": 4, "fit_window": 4, "smooth": 0.3},
    "best-nm": {**ABSORB, "wake_mult": 4, "fit_window": 4, "smooth": 0.3, "noise": (0.1, 0.0, 1.0)},
    "best-nm-agree": {**ABSORB, "wake_mult": 4, "fit_window": 4, "smooth": 0.3, "noise": (0.1, 0.0, 1.0),
                      "agree": True},
    "best-nm-diverse": {**ABSORB, "wake_mult": 4, "fit_window": 4, "smooth": 0.3, "noise": (0.1, 0.0, 1.0),
                        "agree": "diverse"},
}


@dataclass
class Cfg:
    generations: int = 4
    cycles_per_gen: int = 3
    n_train: int = 24
    n_val: int = 12
    n_sealed: int = 24
    budget: int = 6000
    max_len: int = 8
    lib_candidates: int = 4
    lib_max: int = 24
    min_count: int = 3
    disc_max_len: int = 4
    n_concepts: int = 64          # GrammarWorld concepts pre-generated (one arrives per cycle): horizon <= n - 3 cycles
    iid_train_depths: tuple = (1, 2, 3, 4, 5)
    iid_sealed_depths: tuple = (2, 3, 4, 5)


def mdl_select(corpus: list[tuple], lib_forms: list[set], cand_forms: list[tuple[tuple, set]], max_pick: int):
    """Greedy MDL lexicon selection (v25). Description length of the corpus = the number of tokens in its cheapest
    parse, where a token is a primitive or any surface form of an active pattern (a pattern is a behavioural group:
    every chunk with the same fingerprint), plus, for each new entry, the tokens needed to spell it and one for the
    entry itself. Repeatedly add the candidate that shortens the total most; stop when none does. Joint selection
    discounts decoys: once the true units are in, a chunk that straddles them no longer compresses anything.
    lib_forms: forms of the current library's patterns; cand_forms: (representative, forms) per candidate.
    Returns (representatives in pick order, ops, {rep: ids of corpus programs containing one of its forms}) with
    ops = substring lookups (charged by the caller)."""
    ops = 0
    active: set = set().union(*lib_forms) if lib_forms else set()

    def ntok(x, act, lens):
        nonlocal ops
        n = len(x)
        dp = [0] + [0] * n
        for i in range(1, n + 1):
            b = dp[i - 1] + 1
            for L in lens:
                if L <= i:
                    ops += 1
                    if dp[i - L] + 1 < b and x[i - L:i] in act:
                        b = dp[i - L] + 1
            dp[i] = b
        return dp[n]

    lens = sorted({len(f) for f in active} | {len(f) for _, fs in cand_forms for f in fs})
    # an entry may be a list of equivalent programs (e.g. commutation variants): its length is the minimum over them
    corpus = [x if isinstance(x, list) else [x] for x in corpus]
    index: dict = defaultdict(set)                 # substring -> ids of corpus entries containing it
    for i, xs in enumerate(corpus):
        for x in xs:
            for L in lens:
                for j in range(len(x) - L + 1):
                    index[x[j:j + L]].add(i)

    def ntok_e(xs, act):
        return min(ntok(x, act, lens) for x in xs)
    N = [ntok_e(xs, active) for xs in corpus]
    remaining = [(rep_, fs, set().union(*(index.get(f, set()) for f in fs))) for rep_, fs in cand_forms]
    picked, aff_of = [], {}
    while remaining and len(picked) < max_pick:
        best, best_gain = None, 0.0
        for k, (rep_, fs, aff) in enumerate(remaining):
            if not aff:
                continue
            act = active | fs
            saved = sum(N[i] - ntok_e(corpus[i], act) for i in aff)
            gain = saved - ntok(rep_, active, lens) - 1
            if gain > best_gain:
                best, best_gain = k, gain
        if best is None:
            break
        rep_, fs, aff = remaining.pop(best)
        active |= fs
        for i in aff:
            N[i] = ntok_e(corpus[i], active)
        picked.append(rep_)
        aff_of[rep_] = aff
    return picked, ops, aff_of


def parse(seq: tuple, library: list[tuple]) -> list[int]:
    """Greedy longest-match of a base program into token ids (primitives + library)."""
    lib = sorted(((t, N_STEPS + i) for i, t in enumerate(library)), key=lambda x: -len(x[0]))
    out, i = [], 0
    while i < len(seq):
        for t, tid in lib:
            if seq[i:i + len(t)] == t:
                out.append(tid)
                i += len(t)
                break
        else:
            out.append(seq[i])
            i += 1
    return out


def run_arm(job) -> dict:
    world_name, arm, seed, cfg = job
    use_lib, use_compile, use_grow, use_disc, use_oracle = ARMS[arm]
    opt = ARM_OPTS.get(arm, {})
    lib_candidates = opt.get("lib_candidates", cfg.lib_candidates)
    min_count = opt.get("min_count", cfg.min_count)
    lib_max = opt.get("lib_max", cfg.lib_max)
    turnover = opt.get("turnover", 2)
    if world_name == "iid":
        world = IIDWorld(seed)
    elif world_name == "deep":
        world = GrammarWorld(seed, n_concepts=cfg.n_concepts, p_existing=0.75, len_every=4)
    else:
        world = GrammarWorld(seed, n_concepts=cfg.n_concepts)
    deep = world_name == "deep"

    def max_len():                       # the solver's (and dreams') program length bound follows the world
        return world.task_len(cycle) if deep else cfg.max_len
    train_d, sealed_d = cfg.iid_train_depths, cfg.iid_sealed_depths
    library: list[tuple] = []
    solutions: list[tuple] = []          # accumulated verified base programs (train + val only; never sealed)
    sol_cycle: list[int] = []            # cycle in which each solution was found (for fit_window)
    extras: list[tuple] = []             # (cycle, main solution, further verified solutions): diverse wake, mining only
    near_log: list[tuple] = []           # (cycle, near-miss program of a failed wake task): nm_mine, mining only
    wake_log: list[tuple] = []           # (cycle, task, verified solution) of solved wake tasks: sgate evidence
    comm_cache: dict = {}                # (step, step) -> commutes on the probes (mdl_comm)
    wake_mult = opt.get("wake_mult", 1)
    fit_window = opt.get("fit_window")
    orc_lag = opt.get("oracle_lib_lag")

    def add_solutions(seqs):
        solutions.extend(seqs)
        sol_cycle.extend([cycle] * len(seqs))
    order = 0
    prior = Prior(N_STEPS, 0)
    disc = Discovery(seed, scale_confirm=opt.get("scale_confirm", False)) if use_disc else None
    disc_log = []
    ledger = Counter()
    cycles = []
    t0 = time.time()

    def make_prior(lib, ordr):
        if use_oracle:
            return OraclePrior([(i,) for i in range(N_STEPS)] + lib, world.oracle(cycle))
        sols = solutions if fit_window is None else \
            [s for s, c in zip(solutions, sol_cycle) if c > cycle - fit_window]
        if not (use_compile or ordr) or not sols:
            return Prior(N_STEPS + len(lib), 0)
        return Prior(N_STEPS + len(lib), ordr, mix=opt.get("smooth", 0.0)).fit([parse(s, lib) for s in sols])

    noise, agree = opt.get("noise"), opt.get("agree", False)
    probes = reachable_probes(random.Random(99_000 + seed), 16)
    cand_seen: dict = {}                 # candidate fingerprint -> cycles in which it was tested (persistence gate)
    tcpol = None
    if opt.get("tc"):
        data, du = dream_trajectories(opt.get("tc_dreams", 6000), random.Random(88_000 + seed))
        tcpol = StepPolicy().train(data, seed=seed)
        ledger["dream"] += du
        ledger["policy_train"] += tcpol.train_units

    def mk(lib, pr, forb, max_pat, budget, max_len, noise=None, salt=0):
        if tcpol is not None:
            return TCSolver(lib, pr, forb, max_pat, budget, max_len, noise, salt, policy=tcpol,
                            beta=opt.get("tc_beta", 1.0), feat_units=opt.get("tc_feat_units", 23),
                            neutral=opt.get("tc_neutral", False))
        return Solver(lib, pr, forb, max_pat, budget, max_len, noise, salt)

    def solver(lib, pr, exact=False):
        forb = frozenset(disc.forbidden) if disc else frozenset()
        return mk(lib, pr, forb, (disc.length if disc else 0), cfg.budget, max_len(),
                  noise=None if exact else noise)

    def plain_solver(lib, pr, exact=False):
        forb = frozenset(disc.forbidden) if disc else frozenset()
        return Solver(lib, pr, forb, (disc.length if disc else 0), cfg.budget, max_len(),
                      noise=None if exact else noise)

    def evaluate(sv, tasks):
        res = [sv.solve(t) for t in tasks]
        if agree and sv.noise:
            pr2 = Prior(len(sv.tokens), 0) if agree == "diverse" else sv.prior
            sv2 = mk(sv.tokens[N_STEPS:], pr2, sv.forbidden, sv.max_pat, sv.budget, sv.max_len, sv.noise, 1)
            for i, (r, t) in enumerate(zip(res, tasks)):
                if r.solved:
                    r2 = sv2.solve(t)
                    ok = r2.solved and run_many(r.seq, probes) == run_many(r2.seq, probes)
                    res[i] = Attempt(ok, r.cost + r2.cost + (2 * len(probes) if r2.solved else 0),
                                     r.seq if ok else (), r.tokens if ok else ())
        return res, sum(r.solved for r in res), sum(r.cost for r in res)

    cycle = 0
    for g in range(cfg.generations):
        # ---- generation boundary: discover, grow, compile (with a gate) -----------------------------------
        if g > 0:
            if use_disc and not disc.frozen and disc.length < min(g + 1, cfg.disc_max_len):
                gate = opt.get("disc_gate", False)
                if gate:
                    val = world.stream("gate", cycle, 2 * cfg.n_val, train_d)
                    _, b_s, b_c = evaluate(solver(library, prior), val)
                    ledger["disc_gate"] += b_c
                while disc.length < min(g + 1, cfg.disc_max_len) and not disc.frozen:
                    u0 = disc.units
                    disc.grow()
                    if gate and disc.length >= 2:
                        _, n_s, n_c = evaluate(solver(library, prior), val)
                        ledger["disc_gate"] += n_c
                        if opt.get("disc_amortised"):
                            # admit if the saving per task, over the tasks still to come, pays for this level's discovery
                            future = (cfg.generations - g) * cfg.cycles_per_gen * (cfg.n_train + cfg.n_val + cfg.n_sealed)
                            ok = n_s >= b_s and (b_c - n_c) / len(val) * future >= disc.units - u0
                        else:
                            ok = n_s > b_s or (n_s == b_s and n_c < (1 - opt.get("disc_margin", 0.0)) * b_c)
                        disc_log.append({"generation": g, "level": disc.length, "kept": ok,
                                         "val_solved": [b_s, n_s], "val_cost": [b_c, n_c]})
                        if ok:
                            b_s, b_c = n_s, n_c
                        else:
                            disc.revert_level(disc.length)
                if disc.length >= cfg.disc_max_len:
                    disc.frontier = {}                             # no further growth: free the outputs
                ledger["discover"] = int(disc.units)
            if tcpol is not None and opt.get("tc_self"):
                # the recognition policy co-evolves with the library: dreams from the learner's own library + prior
                # (a macro gets its own output class), mixed 1:1 with uniform primitive dreams; warm start.
                # tc_self_uniform: the dream-volume control (same number of dreams, all uniform primitive programs)
                lib_d = list(world.available(cycle)) if use_oracle else library
                pri_d = make_prior(lib_d, 0) if use_oracle else prior
                cap = opt.get("tc_cap")
                if cap is None:
                    tcpol.extend(lib_d)
                else:
                    # bounded capacity: classes for at most `cap` library tokens, the most used under the prior
                    # (ties: newest first); pruned and unranked tokens lose their class
                    rank = sorted(range(len(lib_d)), key=lambda i: (pri_d.nlp((), N_STEPS + i), -i))
                    tcpol.reclass([lib_d[i] for i in rank[:cap]])
                rng_d = random.Random(66_000 + 1_000 * seed + g)
                if opt.get("tc_self_uniform"):
                    d1, u1 = dream_trajectories(opt["tc_self"], rng_d)
                else:
                    d1, u1 = library_dreams(opt["tc_self"], rng_d, lib_d, pri_d, tcpol, max_len=max(8, max_len()))
                d2, u2 = dream_trajectories(opt["tc_self"], rng_d)
                tcpol.train(d1 + d2, epochs=2, lr=0.05, seed=seed + g)
                ledger["dream"] += u1 + u2
                ledger["policy_train"] += tcpol.train_units
            if use_compile:
                new_order = min(g, 2) if use_grow else 0
                val = world.stream("val", cycle, cfg.n_val, train_d)
                old_res, old_s, old_c = evaluate(solver(library, prior), val)
                cand = make_prior(library, new_order)
                new_res, new_s, new_c = evaluate(solver(library, cand), val)
                ledger["compile_gate"] += old_c + new_c
                if new_s > old_s or (new_s == old_s and new_c <= old_c):
                    prior, order = cand, new_order
        for _ in range(cfg.cycles_per_gen):
            if use_oracle:
                library_now = [c for c in world.available(cycle)]
                prior = make_prior(library_now, 0)
                sv = solver(library_now, prior)
            else:
                if orc_lag is not None:
                    library = list(world.available(cycle - orc_lag))
                    prior = make_prior(library, order)
                sv = solver(library, prior)
            if wake_mult != 1:
                sv = mk(sv.tokens[N_STEPS:], sv.prior, sv.forbidden, sv.max_pat, cfg.budget * wake_mult, max_len(),
                            sv.noise)
            if opt.get("diverse"):
                sv.n_extra, sv.div_mult = opt["diverse"], opt.get("div_mult", 2.0)
            # ---- wake: solve training tasks at the world's current state ----------------------------------
            train = world.stream("train", cycle, cfg.n_train, train_d)
            tr_res, tr_s, tr_c = evaluate(sv, train)
            ledger["wake"] += tr_c
            n_extra_found = sum(len(r.extra) for r in tr_res)
            wake_log.extend((cycle, t, r.seq) for r, t in zip(tr_res, train) if r.solved)
            prel_of, ev_of = {}, {}
            nmm = opt.get("nm_mine")
            n_near = 0
            if nmm:   # near-miss mining with an EXACT verifier: example-fitting programs of failed tasks, never solutions
                near = [r.near for r in tr_res if not r.solved and r.near]
                n_near = len(near)
                if nmm == "all":
                    add_solutions(near)          # mining and the prior fit (what the noisy verifier did implicitly)
                else:
                    near_log.extend((cycle, x) for x in near)       # mining only
            extras.extend((cycle, r.seq, r.extra) for r in tr_res if r.solved and r.extra)
            fm = opt.get("frontier_mult")
            if fm:   # frontier-targeted amplification: re-solve only the failed tasks with a much larger budget
                svf = mk(sv.tokens[N_STEPS:], sv.prior, sv.forbidden, sv.max_pat, cfg.budget * fm, max_len(), sv.noise)
                for i, (r, t) in enumerate(zip(tr_res, train)):
                    if not r.solved:
                        r2 = svf.solve(t)
                        ledger["wake"] += r2.cost
                        if r2.solved:
                            tr_res[i] = r2
                tr_s = sum(r.solved for r in tr_res)
            audit = opt.get("audit", 0.0)
            if audit:   # external ground truth on a random share of accepted wake solutions (delayed human/world feedback)
                ar = random.Random(55_000 + 1_000 * seed + cycle)
                kept = []
                for r, t in zip(tr_res, train):
                    if r.solved and ar.random() < audit:
                        ledger["audit"] += 2 * len(t.te_in)
                        if run_many(r.seq, t.te_in) != t.te_out:
                            continue
                    kept.append(r)
                add_solutions([r.seq for r in kept if r.solved])
            else:
                add_solutions([r.seq for r in tr_res if r.solved])
            n_false = sum(1 for r, t in zip(tr_res, train) if r.solved and run_many(r.seq, t.te_in) != t.te_out)
            admitted, pruned, rejected, cand_log = [], [], [], []
            n_comp_used = n_comp_solved = n_comp_admitted = 0
            promoted = []
            # ---- sleep: abstraction with compute-matched admission ----------------------------------------
            if use_lib:
                counts = Counter()
                mw = opt.get("mine_window")

                lib_now = list(library)

                def chunks(s):
                    out = {s[i:i + L] for L in (2, 3, 4) for i in range(len(s) - L + 1)}
                    if opt.get("hier_mine") and lib_now:
                        # hierarchical: also 2-4 token chunks of the parse under the current library, so a macro
                        # can be built from macros (base-step chunks alone cap a new concept at 4 steps)
                        tk = [(t,) if t < N_STEPS else lib_now[t - N_STEPS] for t in parse(s, lib_now)]
                        for L in (2, 3, 4):
                            for i in range(len(tk) - L + 1):
                                if any(len(x) > 1 for x in tk[i:i + L]):
                                    out.add(tuple(itertools.chain.from_iterable(tk[i:i + L])))
                    return out
                Kc = opt.get("mdl_comm", 0)
                variants = None
                if Kc:
                    # commutation closure: programs reachable by swapping adjacent steps that commute (checked on the
                    # probes); a task's chunks are the union over its variants, and MDL scores it by its best variant
                    def commutes(a, b):
                        v = comm_cache.get((a, b))
                        if v is None:
                            ledger["mining"] += 4 * len(probes) / 4
                            v = comm_cache[(a, b)] = comm_cache[(b, a)] = \
                                run_many((a, b), probes) == run_many((b, a), probes)
                        return v

                    def variants(x):
                        seen, frontier = {x}, [x]
                        while frontier and len(seen) < Kc:
                            y = frontier.pop(0)
                            for i in range(len(y) - 1):
                                if y[i] != y[i + 1] and commutes(y[i], y[i + 1]):
                                    z = y[:i] + (y[i + 1], y[i]) + y[i + 2:]
                                    if z not in seen and len(seen) < Kc:
                                        seen.add(z)
                                        frontier.append(z)
                        return sorted(seen, key=lambda z: z != x)
                for s in (solutions if mw is None else [x for x, c in zip(solutions, sol_cycle) if c > cycle - mw]):
                    counts.update(set().union(*map(chunks, variants(s))) if Kc else chunks(s))
                # diverse solutions: each task contributes the union of its solutions' chunks (a chunk counts once
                # per task), so a concept the first solution factored differently can still recur across tasks
                for c0, x in near_log:
                    if mw is None or c0 > cycle - mw:
                        counts.update(chunks(x))
                reinforce = opt.get("div_reinforce")
                x_tasks = []
                for c0, main, ex in extras:
                    if mw is None or c0 > cycle - mw:
                        if reinforce:          # fingerprinted after the groups are built (below)
                            x_tasks.append((chunks(main), set().union(*map(chunks, ex))))
                        else:
                            counts.update(set().union(*map(chunks, ex)) - chunks(main))
                if opt.get("fp_mine"):
                    # behavioural mining: merge equivalent surface forms by fingerprint; skip what the library or a
                    # single primitive (or the identity) already covers; represent a group by its commonest form
                    covered = {run_many(t, probes) for t in library} | {run_many((i,), probes) for i in range(N_STEPS)}
                    covered.add(probes)
                    groups: dict = defaultdict(Counter)
                    fpc = {}

                    def fp(ch):
                        k = fpc.get(ch)
                        if k is None:
                            ledger["mining"] += len(ch) * len(probes) / 4
                            k = fpc[ch] = run_many(ch, probes)
                        return k
                    for ch, c in counts.items():
                        k = fp(ch)
                        if k not in covered:
                            groups[k][ch] += c
                    # div_reinforce: a task's extra solutions only add to behavioural groups the main solutions
                    # already formed, once per task per function, and only functions its own main solution lacked
                    for main_ch, ex_ch in x_tasks:
                        have = {fp(ch) for ch in main_ch}
                        for ch in sorted(ex_ch):
                            k = fp(ch)
                            if k in groups and k not in have:
                                groups[k][ch] += 1
                                have.add(k)
                    cands = []
                    for sc in groups.values():
                        tot = sum(sc.values())
                        rep_ = min(sc, key=lambda x: (-sc[x], len(x)))
                        if tot >= min_count:
                            cands.append((tot * (len(rep_) - 1), rep_))
                else:
                    cands = [(c * (len(ch) - 1), ch) for ch, c in counts.items()
                             if c >= min_count and ch not in library]
                cands = [ch for _, ch in sorted(cands, reverse=True)[: opt.get("mdl_pool", lib_candidates)]]
                win_fps = None
                if opt.get("mdl"):
                    # MDL lexicon selection over the window's solution corpus (see mdl_select); the pool is the top
                    # mdl_pool groups by the old score, each pattern matching every surface form with its fingerprint
                    by_fp: dict = defaultdict(set)
                    for ch, k in fpc.items():
                        by_fp[k].add(ch)
                    win_fps = set(by_fp)
                    lib_forms = [by_fp.get(run_many(t, probes), set()) | {t} for t in library]
                    corpus = [x for x, c in zip(solutions, sol_cycle) if mw is None or c > cycle - mw]
                    if variants is not None:
                        corpus = [variants(x) for x in corpus]
                    cand_forms = [(ch, by_fp[fp(ch)] | {ch}) for ch in cands]
                    cands, mops, aff_of = mdl_select(corpus, lib_forms, cand_forms, lib_candidates)
                    ledger["mining"] += mops / 3       # a lookup ~ a slice + hash of ~5 elements; a unit ~ 32 ops
                    if opt.get("sgate"):
                        # stratified gate inputs: relevance rate, and the most recent wake tasks whose verified
                        # solution contains one of the candidate's forms (its evidence)
                        forms_of = dict(cand_forms)
                        for ch in cands:
                            prel_of[ch] = len(aff_of[ch]) / max(1, len(corpus))
                            fs = forms_of[ch]
                            ev = [t for c0, t, x in reversed(wake_log) if (mw is None or c0 > cycle - mw)
                                  and any(x[i:i + len(f)] == f for f in fs for i in range(len(x) - len(f) + 1))]
                            ev_of[ch] = ev[: opt["sgate"]]
                K = opt.get("compose", 0)
                failed = [t for r, t in zip(tr_res, train) if not r.solved]
                if K and failed:
                    # anticipatory composition: propose A+B from library and primitives before they are observed,
                    # screen all of them at once on the tasks just failed (at the wake's own budget, so a solve is
                    # due to the compositions, not to more search), and promote the ones the search uses
                    toks = [(i,) for i in range(N_STEPS)] + list(library)
                    covered = {run_many(t, probes) for t in toks} | {probes}
                    tie = random.Random(77_000 + 1_000 * seed + cycle)   # unfitted prior: break ties at random
                    best: dict = {}
                    for ia, a in enumerate(toks):
                        for ib, b in enumerate(toks):
                            ab = a + b
                            if len(ab) > 4:
                                continue
                            ledger["compose"] += len(ab) * len(probes) / 4
                            k = run_many(ab, probes)
                            if k in covered:
                                continue
                            sc = (prior.nlp((), ia) + prior.nlp((), ib), tie.random())
                            if k not in best or sc < best[k][0]:
                                best[k] = (sc, ab)
                    comps = [ab for _, ab in sorted(best.values())[:K]]
                    if comps:
                        trial = list(library) + comps
                        tp = make_prior(trial, order)
                        svc = solver(trial, tp)
                        svc.budget = cfg.budget * opt.get("compose_mult", wake_mult)
                        res, n_comp_solved, c_ = evaluate(svc, failed)
                        ledger["compose"] += c_
                        used = Counter()
                        for r in res:
                            if r.solved:
                                for tid in r.tokens:
                                    if tid >= N_STEPS + len(library):
                                        used[trial[tid - N_STEPS]] += 1
                        if opt.get("compose_add", True):
                            add_solutions([r.seq for r in res if r.solved])
                        promoted = [ab for ab, _ in used.most_common() if ab not in cands]
                        n_comp_used = len(promoted)
                        cands = promoted + cands
                cand_log = [list(ch) for ch in cands]
                if cands:
                    val = world.stream("val", cycle, cfg.n_val, train_d)
                    # tc_admit_plain: the gate measures a token's value to PLAIN search (the vocabulary's own worth);
                    # wake and sealed keep the recognition policy. Decouples absorption from recognition.
                    gate_solver = plain_solver if opt.get("tc_admit_plain") else solver
                    _, b_s, b_c = evaluate(gate_solver(library, prior), val)
                    ledger["admission"] += b_c
                    res = []          # never re-add a stale result if the library is already full
                    pre_base = None
                    for ch in cands:
                        if len(library) >= lib_max:
                            break
                        trial = library + [ch]
                        tp = make_prior(trial, order) if use_compile else Prior(N_STEPS + len(trial), 0)
                        snap = None
                        if tcpol is not None and opt.get("tc_dream_in"):
                            # give the candidate a provisional recognition class from dreams that use it, so the gate
                            # asks whether a solver that can RECOGNISE the token does better with it
                            snap = tcpol.snapshot()
                            tcpol.extend([ch])
                            rng_c = random.Random(44_000 + 1_000 * seed + 37 * cycle + len(admitted) + len(rejected))
                            dd, du_ = library_dreams(opt["tc_dream_in"], rng_c, trial, tp, tcpol, force=N_STEPS + len(trial) - 1)
                            dd2, du2 = dream_trajectories(opt["tc_dream_in"], rng_c) if opt.get("tc_dream_in_uniform") \
                                else ([], 0)
                            tcpol.train(dd + dd2, epochs=3, lr=0.1, seed=cycle, incremental=True,
                                        only=tcpol.cls[ch])
                            ledger["dream"] += du_ + du2
                            ledger["policy_train"] += tcpol.train_units
                        ps = opt.get("prescreen")
                        if ps:
                            # cheap pre-screen on the first `ps` validation tasks with the same criterion (used, no
                            # loss in solves vs the current library on those tasks); only survivors get the full test
                            if pre_base is None:
                                pre_base = evaluate(gate_solver(library, prior), val[:ps])
                                ledger["admission"] += pre_base[2]
                            pres, pre_s, pre_c = evaluate(gate_solver(trial, tp), val[:ps])
                            ledger["admission"] += pre_c
                            pre_used = sum(1 for r in pres if r.solved and (N_STEPS + len(trial) - 1) in r.tokens)
                            if pre_used == 0 or pre_s < pre_base[1]:
                                rejected.append({"chunk": list(ch), "solved": [pre_base[1], pre_s],
                                                 "cost": [pre_base[2], pre_c], "used": pre_used, "prescreen": True})
                                if snap is not None:
                                    tcpol.restore(snap)
                                continue
                        res, s_, c_ = evaluate(gate_solver(trial, tp), val)
                        ledger["admission"] += c_
                        used = sum(1 for r in res if r.solved and (N_STEPS + len(trial) - 1) in r.tokens)
                        # persistence gate: structure the world keeps reusing recurs as a candidate across cycles;
                        # such a candidate is admitted on a no-harm test even if today's solver does not use it
                        # (today's redundant concept is tomorrow's parent). Others keep the strict gate.
                        persistent = False
                        if opt.get("persist_gate"):
                            kf = run_many(ch, probes)
                            seen_c = cand_seen.setdefault(kf, set())
                            seen_c.add(cycle)
                            persistent = len([c0 for c0 in seen_c if c0 > cycle - opt["persist_gate"]]) >= 2
                        no_harm = s_ >= b_s and c_ <= 1.02 * b_c
                        mdl_ok = opt.get("mdl_gate") is not None and s_ >= b_s and c_ <= (1 + opt["mdl_gate"]) * b_c
                        if opt.get("sgate") and ch in ev_of:
                            # stratified (importance-sampled) estimate of the cost change per future task:
                            # p_rel x change on the tasks it is relevant to (its evidence, re-solved with and
                            # without it) + (1 - p_rel) x change on random validation tasks (dilution)
                            evs = ev_of[ch]
                            d_rel = gain_rel = 0
                            if evs:
                                r0 = [gate_solver(library, prior).solve(t) for t in evs]
                                r1 = [gate_solver(trial, tp).solve(t) for t in evs]
                                ledger["admission"] += sum(r.cost for r in r0) + sum(r.cost for r in r1)
                                d_rel = (sum(r.cost for r in r1) - sum(r.cost for r in r0)) / len(evs)
                                gain_rel = sum(r.solved for r in r1) - sum(r.solved for r in r0)
                            pr_ = prel_of.get(ch, 0.0)
                            est = pr_ * d_rel + (1 - pr_) * (c_ - b_c) / len(val)
                            mdl_ok = s_ >= b_s and (est < 0 or gain_rel > 0)
                        if ((s_ > b_s or (s_ == b_s and c_ < b_c)) and used > 0) or (persistent and no_harm) or mdl_ok:
                            library, prior, b_s, b_c = trial, tp, s_, c_
                            pre_base = None                     # the library changed: re-baseline the pre-screen
                            admitted.append([STEP_NAMES[i] for i in ch])
                            n_comp_admitted += ch in promoted
                        else:
                            rejected.append({"chunk": list(ch), "solved": [b_s, s_], "cost": [b_c, c_], "used": used})
                            if snap is not None:
                                tcpol.restore(snap)
                    add_solutions([r.seq for r in res if r.solved])
                # turnover: drop library entries no verified solution of the last two cycles would use
                recent = solutions[-2 * turnover * cfg.n_train:]
                keep = [t for t in library if any(t == s[i:i + len(t)] for s in recent for i in range(len(s)))
                        or (win_fps is not None and run_many(t, probes) in win_fps)]   # mdl: any equivalent form
                if len(keep) < len(library):
                    pruned = [[STEP_NAMES[i] for i in t] for t in library if t not in keep]
                    library = keep
                    prior = make_prior(library, order) if use_compile else Prior(N_STEPS + len(library), 0)
            # ---- sealed evaluation (never used for learning) ----------------------------------------------
            if use_oracle:
                sv = solver([c for c in world.available(cycle)], prior, exact=True)
            else:
                sv = solver(library, prior, exact=True)
            sealed = world.stream("sealed", cycle, cfg.n_sealed, sealed_d)
            se_res, se_s, se_c = evaluate(sv, sealed)
            ledger["sealed"] += se_c
            cov = None
            if world_name in ("grammar", "deep"):
                lib_fp = {run_many(t, probes) for t in (world.available(cycle) if use_oracle else library)}
                cs = world.available(cycle)
                pr = world.element_probs(cycle)
                hit = [c for c in cs if run_many(c, probes) in lib_fp]
                cov = {"usage": round(sum(pr[c] for c in hit) / sum(pr[c] for c in cs), 3),
                       "newest5": sum(1 for c in cs[-5:] if run_many(c, probes) in lib_fp), "n": len(hit)}
            cycles.append({
                "coverage": cov,
                "generation": g, "cycle": cycle, "order": order, "library": len(library),
                "forbidden": len(disc.forbidden) if disc else 0,
                "train_solved": tr_s / len(train), "train_false_accepts": n_false, "sealed_solve": se_s / len(sealed),
                "sealed_costs": [r.cost for r in se_res], "sealed_solved": [r.solved for r in se_res],
                "sealed_depths": [len(t.steps) for t in sealed],
                "admitted": admitted, "pruned": pruned, "composed_promoted": n_comp_used, "composed_solved": n_comp_solved,
                "composed_admitted": n_comp_admitted, "rejected": rejected, "candidates": cand_log,
                "extra_solutions": n_extra_found, "near_misses": n_near, "policy_classes": tcpol.n_out if tcpol is not None else None,
                "wake_solutions": [list(r.seq) for r in tr_res if r.solved] if opt.get("trace") else None,
                "wake_trace": [{"steps": list(t.steps), "solved": r.solved, "seq": list(r.seq)} for r, t in zip(tr_res, train)]
                if opt.get("trace") else None,
                "ledger_total": sum(ledger.values()),
            })
            cycle += 1
    out = {"world": world_name, "arm": arm, "seed": seed, "cfg": asdict(cfg), "cycles": cycles,
           "ledger": dict(ledger), "seconds": round(time.time() - t0, 1),
           "final_library": [[STEP_NAMES[i] for i in t] for t in library],
           "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 20 if sys.platform == "darwin" else 1 << 10))}
    if disc:
        out["discovery"] = {"canonical_counts": disc.canonical_counts, "forbidden": len(disc.forbidden),
                            "levels_kept": disc.length, "gate_log": disc_log,
                            "false_rule_rate": disc.false_rules(), "units": int(disc.units)}
    return out


# ----------------------------------------------------------------------------------------------- budget sweep

def budget_sweep(job) -> dict:
    world_name, seed, cfg, mults = job
    world = IIDWorld(seed) if world_name == "iid" else GrammarWorld(seed)
    res = {}
    last = cfg.generations * cfg.cycles_per_gen - 1
    tasks = world.stream("sealed", last, cfg.n_sealed, cfg.iid_sealed_depths)
    for m in mults:
        sv = Solver([], Prior(N_STEPS, 0), frozenset(), 0, cfg.budget * m, cfg.max_len)
        r = [sv.solve(t) for t in tasks]
        res[m] = sum(a.solved for a in r) / len(r)
    return {"world": world_name, "seed": seed, "solve_by_budget_mult": res}


# ----------------------------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--worlds", nargs="+", default=["iid", "grammar"])
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--out", default="results/cac_scale_sim")
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--generations", type=int, default=None)
    ap.add_argument("--n-sealed", type=int, default=None)
    ap.add_argument("--disc-max-len", type=int, default=None)
    ap.add_argument("--concepts", type=int, default=None, help="GrammarWorld concepts (default 64: ~20 generations)")
    ap.add_argument("--skip-existing", action="store_true", help="skip (world, arm, seed) whose result file exists")
    ap.add_argument("--no-sweep", action="store_true", help="skip the base-solver budget sweep")
    a = ap.parse_args()
    cfg = Cfg()
    for k, v in (("generations", a.generations), ("n_sealed", a.n_sealed), ("disc_max_len", a.disc_max_len),
                 ("n_concepts", a.concepts)):
        if v is not None:
            setattr(cfg, k, v)
    if a.quick:
        cfg = Cfg(generations=2, cycles_per_gen=2, n_train=8, n_val=6, n_sealed=8, budget=2000)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(w, arm, s, cfg) for w in a.worlds for s in a.seeds for arm in a.arms
            if not (arm.startswith("oracle") and w == "iid")]      # the iid world has no concept list
    if a.skip_existing:
        jobs = [j for j in jobs if not (out / f"{j[0]}__{j[1]}__s{j[2]}.json").exists()]
    sweeps = [] if a.no_sweep else [(w, s, cfg, (1, 2, 4, 8)) for w in a.worlds for s in a.seeds]
    print(f"{len(jobs)} jobs, {len(sweeps)} sweeps, {a.procs} procs", flush=True)
    with Pool(a.procs) as pool:
        for r in pool.imap_unordered(run_arm, jobs):
            (out / f"{r['world']}__{r['arm']}__s{r['seed']}.json").write_text(json.dumps(r))
            last = r["cycles"][-1]
            print(f"{r['world']:8s} {r['arm']:12s} s{r['seed']}  sealed {last['sealed_solve']:.2f}  "
                  f"lib {last['library']:2d}  forb {last['forbidden']:5d}  {r['seconds']:6.0f}s", flush=True)
        for r in pool.imap_unordered(budget_sweep, sweeps):
            (out / f"{r['world']}__budget__s{r['seed']}.json").write_text(json.dumps(r))
            print("budget sweep", r["world"], r["seed"], r["solve_by_budget_mult"], flush=True)


if __name__ == "__main__":
    main()
