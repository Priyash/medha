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
                 p_concept: float = 0.75, max_task_len: int = 8):
        self.seed, self.max_len, self.zipf, self.p_concept, self.max_task_len = seed, max_len, zipf, p_concept, max_task_len
        rng = random.Random(7_000 + seed)
        self.concepts: list[tuple] = []
        while len(self.concepts) < 64:
            parts = []
            for _ in range(2):
                if self.concepts and rng.random() < p_existing:
                    parts.append(rng.choice(self.concepts))
                else:
                    parts.append((rng.randrange(N_STEPS),))
            c = parts[0] + parts[1]
            if len(c) <= max_len and c not in self.concepts and len(set(c)) > 1:
                self.concepts.append(c)
        self.n0 = n0

    def available(self, cycle: int) -> list[tuple]:
        return self.concepts[: self.n0 + cycle]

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
            if len(steps) > self.max_task_len:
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


class Solver:
    def __init__(self, library: list[tuple], prior, forbidden: frozenset, max_pat: int, budget: int, max_len: int = 6,
                 noise: tuple | None = None, salt: int = 0):
        self.tokens = [(i,) for i in range(N_STEPS)] + list(library)
        self.prior, self.forbidden, self.max_pat = prior, forbidden, max_pat
        self.budget, self.max_len = budget, max_len
        self.noise, self.salt = noise, salt     # noise = (trap rate, random false-positive rate): learning-time only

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
        while heap and units < self.budget:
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
                        return Attempt(True, units, base, toks)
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
        if self.noise:
            fp = self._false_positive(task, near_miss)
            if fp:
                return fp
        return Attempt(False, self.budget)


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
    "disc-amort": (False, False, False, True,    False),
}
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
    iid_train_depths: tuple = (1, 2, 3, 4, 5)
    iid_sealed_depths: tuple = (2, 3, 4, 5)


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
    world = IIDWorld(seed) if world_name == "iid" else GrammarWorld(seed)
    train_d, sealed_d = cfg.iid_train_depths, cfg.iid_sealed_depths
    library: list[tuple] = []
    solutions: list[tuple] = []          # accumulated verified base programs (train + val only; never sealed)
    sol_cycle: list[int] = []            # cycle in which each solution was found (for fit_window)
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

    def solver(lib, pr, exact=False):
        forb = frozenset(disc.forbidden) if disc else frozenset()
        return Solver(lib, pr, forb, (disc.length if disc else 0), cfg.budget, cfg.max_len,
                      noise=None if exact else noise)

    def evaluate(sv, tasks):
        res = [sv.solve(t) for t in tasks]
        if agree and sv.noise:
            pr2 = Prior(len(sv.tokens), 0) if agree == "diverse" else sv.prior
            sv2 = Solver(sv.tokens[N_STEPS:], pr2, sv.forbidden, sv.max_pat, sv.budget, sv.max_len, sv.noise, 1)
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
                sv = Solver(sv.tokens[N_STEPS:], sv.prior, sv.forbidden, sv.max_pat, cfg.budget * wake_mult, cfg.max_len,
                            sv.noise)
            # ---- wake: solve training tasks at the world's current state ----------------------------------
            train = world.stream("train", cycle, cfg.n_train, train_d)
            tr_res, tr_s, tr_c = evaluate(sv, train)
            ledger["wake"] += tr_c
            fm = opt.get("frontier_mult")
            if fm:   # frontier-targeted amplification: re-solve only the failed tasks with a much larger budget
                svf = Solver(sv.tokens[N_STEPS:], sv.prior, sv.forbidden, sv.max_pat, cfg.budget * fm, cfg.max_len, sv.noise)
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
            # ---- sleep: abstraction with compute-matched admission ----------------------------------------
            if use_lib:
                counts = Counter()
                mw = opt.get("mine_window")
                for s in (solutions if mw is None else [x for x, c in zip(solutions, sol_cycle) if c > cycle - mw]):
                    seen = set()
                    for L in (2, 3, 4):
                        for i in range(len(s) - L + 1):
                            seen.add(s[i:i + L])
                    counts.update(seen)
                if opt.get("fp_mine"):
                    # behavioural mining: merge equivalent surface forms by fingerprint; skip what the library or a
                    # single primitive (or the identity) already covers; represent a group by its commonest form
                    covered = {run_many(t, probes) for t in library} | {run_many((i,), probes) for i in range(N_STEPS)}
                    covered.add(probes)
                    groups: dict = defaultdict(Counter)
                    for ch, c in counts.items():
                        ledger["mining"] += len(ch) * len(probes) / 4
                        k = run_many(ch, probes)
                        if k not in covered:
                            groups[k][ch] += c
                    cands = []
                    for sc in groups.values():
                        tot = sum(sc.values())
                        rep_ = min(sc, key=lambda x: (-sc[x], len(x)))
                        if tot >= min_count:
                            cands.append((tot * (len(rep_) - 1), rep_))
                else:
                    cands = [(c * (len(ch) - 1), ch) for ch, c in counts.items()
                             if c >= min_count and ch not in library]
                cands = [ch for _, ch in sorted(cands, reverse=True)[: lib_candidates]]
                cand_log = [list(ch) for ch in cands]
                if cands:
                    val = world.stream("val", cycle, cfg.n_val, train_d)
                    _, b_s, b_c = evaluate(solver(library, prior), val)
                    ledger["admission"] += b_c
                    for ch in cands:
                        if len(library) >= lib_max:
                            break
                        trial = library + [ch]
                        tp = make_prior(trial, order) if use_compile else Prior(N_STEPS + len(trial), 0)
                        res, s_, c_ = evaluate(solver(trial, tp), val)
                        ledger["admission"] += c_
                        used = sum(1 for r in res if r.solved and (N_STEPS + len(trial) - 1) in r.tokens)
                        if (s_ > b_s or (s_ == b_s and c_ < b_c)) and used > 0:
                            library, prior, b_s, b_c = trial, tp, s_, c_
                            admitted.append([STEP_NAMES[i] for i in ch])
                        else:
                            rejected.append({"chunk": list(ch), "solved": [b_s, s_], "cost": [b_c, c_], "used": used})
                    add_solutions([r.seq for r in res if r.solved])
                # turnover: drop library entries no verified solution of the last two cycles would use
                recent = solutions[-2 * turnover * cfg.n_train:]
                keep = [t for t in library if any(t == s[i:i + len(t)] for s in recent for i in range(len(s)))]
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
            if world_name == "grammar":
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
                "admitted": admitted, "pruned": pruned, "rejected": rejected, "candidates": cand_log,
                "wake_solutions": [list(r.seq) for r in tr_res if r.solved] if opt.get("trace") else None,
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
    ap.add_argument("--skip-existing", action="store_true", help="skip (world, arm, seed) whose result file exists")
    ap.add_argument("--no-sweep", action="store_true", help="skip the base-solver budget sweep")
    a = ap.parse_args()
    cfg = Cfg()
    for k, v in (("generations", a.generations), ("n_sealed", a.n_sealed), ("disc_max_len", a.disc_max_len)):
        if v is not None:
            setattr(cfg, k, v)
    if a.quick:
        cfg = Cfg(generations=2, cycles_per_gen=2, n_train=8, n_val=6, n_sealed=8, budget=2000)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(w, arm, s, cfg) for w in a.worlds for s in a.seeds for arm in a.arms
            if not (arm == "oracle" and w == "iid")]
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
