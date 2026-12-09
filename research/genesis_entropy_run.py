"""What sets the compute a compounding learner needs to keep pace with a growing world? (genesis-entropy test)

Claim under test (research_notes/CAC at scale/genesis_entropy.md): for a learner whose search prior is not
conditioned on the task, the compute needed to absorb a new concept is about exp(H), where H is the entropy of
the world's choice of that concept's parts (and of the old concepts its tasks reuse) given what the learner
knows. Three regimes follow:
    default   parts and reuse uniform over all history -> H ~ log(pool) -> compute must grow with the pool
    bounded   parts and reuse from a bounded working set (BASE + last K) -> H bounded -> fixed compute suffices
    power     parts and reuse power-law in age (rank^-z, z > 1) -> H bounded -> fixed compute suffices
while concepts keep being built from concepts (no fixed ceiling on what the world presents).

The learner is Medha's surviving configuration from research/unboundedness_run.py (verified mined library +
self-distilled bigram policy refit on the last N certified programs + amplification margin). With
--regime default --schedule fixed it reproduces unboundedness_run.py exactly (same RNG stream).

Schedules: fixed | exp:R (budget x R per generation) | vocab:N0 (budget x max(1, |vocabulary| / N0): the
learner scales its own search with its own vocabulary, which it can observe).

Probe: for each concept born this generation, a separate task made of that concept alone, solved with the
learner's current policy and library before it learns this generation, up to `probe_cap` evaluations
(never used for learning; its compute is not charged). Records (vocabulary size, evaluations to solve,
whether the concept's parents are already absorbed).

    python3 -I research/genesis_entropy_run.py --regime bounded --generations 60 --seeds $(seq 0 19)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from absorption_experiment import BASE, World, mine  # noqa: E402
from unboundedness_run import slope  # noqa: E402

from medha.autonomy import UnboundednessMeter  # noqa: E402
from medha.compounding.abduction import BoundedSearch, compose  # noqa: E402
from medha.compounding.policy_search import BigramPolicy, GuidedSearch  # noqa: E402


class RegimeWorld(World):
    """absorption_experiment.World with the reuse distribution of parts and of old task elements selectable.
    'default' draws exactly the same random numbers as World (so results reproduce)."""

    def __init__(self, seed: int, regime: str = "default", K: int = 8, z: float = 1.5, per_generation: int = 2,
                 steady: bool = False, max_len: int = 8):
        super().__init__(seed, per_generation)
        self.regime, self.K, self.z, self.steady, self.max_len = regime, K, z, steady, max_len
        self.parents: dict = {}

    def _old(self, items: list):
        if self.regime == "default":
            return self.rng.choice(items)
        if self.regime == "bounded":          # callers pass the bounded window itself
            return self.rng.choice(items)
        w = [1.0 / (len(items) - j) ** self.z for j in range(len(items))]   # age rank r = len-1-j, weight (r+1)^-z
        return self.rng.choices(items, w)[0]

    def _draw(self, pool):
        recent = self.concepts[-4:] or BASE
        if self.regime == "default":
            a = self.rng.choice(recent) if self.rng.random() < 0.7 else self.rng.choice(pool)
            return a, self.rng.choice(pool)
        gp = BASE + self.concepts[-self.K:] if self.regime == "bounded" else pool
        a = self.rng.choice(recent) if self.rng.random() < 0.7 else self._old(gp)
        b = self._old(gp) if self.regime == "bounded" else (
            self.rng.choice(BASE) if self.rng.random() < 0.3 else self._old(pool))
        return a, b

    def grow(self, g: int) -> None:
        if self.steady:     # exactly `per` new concepts every generation (retry rejected compositions)
            pool = BASE + self.concepts
            for i in range(self.per):
                for _ in range(200):
                    a, b = self._draw(pool)
                    c = compose(f"c{g}_{i}", (a, b))
                    if not any(c.body == x.body for x in self.concepts) and len(c.body) <= self.max_len:
                        self.concepts.append(c)
                        self.born[c.name] = g
                        self.parents[c.name] = (a, b)
                        break
            return
        pool = BASE + self.concepts
        for i in range(self.per):
            recent = self.concepts[-4:] or BASE
            if self.regime == "default":
                a = self.rng.choice(recent) if self.rng.random() < 0.7 else self.rng.choice(pool)
                b = self.rng.choice(pool)
            else:
                gp = BASE + self.concepts[-self.K:] if self.regime == "bounded" else pool
                a = self.rng.choice(recent) if self.rng.random() < 0.7 else self._old(gp)
                b = self._old(gp) if self.regime == "bounded" else (
                    self.rng.choice(BASE) if self.rng.random() < 0.3 else self._old(pool))
            c = compose(f"c{g}_{i}", (a, b))
            if any(c.body == x.body for x in self.concepts) or len(c.body) > 8:
                continue
            self.concepts.append(c)
            self.born[c.name] = g
            self.parents[c.name] = (a, b)

    def task(self):
        if self.regime == "default":
            return super().task()
        newest = self.concepts[-6:] or BASE
        k = self.rng.choice([1, 2])
        old = self.concepts[-16:] if self.regime == "bounded" else self.concepts
        parts = [self.rng.choice(newest) if self.rng.random() < 0.7 else (self._old(old) if old else self.rng.choice(BASE))
                 for _ in range(k)]
        prog = compose("t", tuple(parts))
        ex = []
        for _ in range(4):
            xs = [self.rng.randint(-5, 9) for _ in range(self.rng.randint(3, 7))]
            ex.append((xs, prog.fn(list(xs))))
        return ex


class ActivationPolicy(BigramPolicy):
    """Bigram with Witten-Bell escape, backed off to a power-law recency ACTIVATION over every symbol (ACT-R
    base-level learning; Anderson & Schooler 1991: the need probability of a memory is a power law of the time
    since each use). Novel continuations - which is what every new concept's second part is - get the escape
    mass T/(N+T) spread by activation, not uniformly over the whole vocabulary.

        act(s)   = sum over uses (incl. admission) of (now - t + 1)^-d          t in generations
        pa(s)    = (1 - eps) act(s) / sum act + eps / n
        p(s|a)   = (c(a,s) + T_a pa(s)) / (N_a + T_a)     (Witten-Bell; p = pa for an unseen context)
    d is either fixed or self-fitted (see fit_decay)."""

    def __init__(self, d: float = 0.5, eps: float = 0.01, backoff: str = "act"):
        super().__init__()
        self.d, self.eps, self.backoff = d, eps, backoff
        self.pa: dict = {}
        self.N: dict = {}
        self.T: dict = {}
        self._cache: dict = {}

    @staticmethod
    def activation(uses: dict, names, now: int, d: float) -> dict:
        return {n: sum(c * (now - t + 1) ** -d for t, c in uses.get(n, {}).items()) for n in names}

    def fit_all(self, programs, uses: dict, names, now: int) -> "ActivationPolicy":
        names = list(names)
        if self.backoff == "act":
            act = self.activation(uses, names, now, self.d)
            z = sum(act.values()) or 1.0
            self.pa = {n: (1 - self.eps) * act[n] / z + self.eps / len(names) for n in names}
        else:
            self.pa = {n: 1.0 / len(names) for n in names}
        self.counts = defaultdict(Counter)
        for p in programs:
            prev = "<s>"
            for s in p:
                self.counts[prev][s] += 1
                prev = s
        self.N = {k: sum(c.values()) for k, c in self.counts.items()}
        self.T = {k: len(c) for k, c in self.counts.items()}
        self._cache = {}
        return self

    def cost(self, prev: str, sym: str, n_symbols: int) -> float:
        key = (prev, sym)
        v = self._cache.get(key)
        if v is None:
            pa = self.pa.get(sym, self.eps / n_symbols)
            c = self.counts.get(prev)
            p = (c[sym] + self.T[prev] * pa) / (self.N[prev] + self.T[prev]) if c else pa
            v = self._cache[key] = -math.log(p)
        return v


DECAYS = (0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)


class DirichletPolicy(BigramPolicy):
    """Medha's Laplace bigram is a Dirichlet prior with a UNIFORM base measure: (c + a) / (N + a n). This keeps
    the concentration a n and replaces only the base measure, by a mixture of uniform and power-law recency
    activation:  p(s|prev) = (c(prev,s) + a n m(s)) / (N_prev + a n),  m = lam / n + (1 - lam) act_d / sum act_d.
    lam = 1 is exactly BigramPolicy. Every new concept's second part is a novel continuation, so m is what
    ranks it."""

    def __init__(self, lam: float = 1.0, d: float = 0.5, alpha: float = 0.5):
        super().__init__(alpha)
        self.lam, self.d = lam, d
        self.m: dict = {}
        self.N: dict = {}
        self._cache: dict = {}

    @staticmethod
    def base_measure(use_log, names, now, lam, d):
        act = ActivationPolicy.activation(use_log, names, now, d)
        z = sum(act.values()) or 1.0
        n = len(names)
        return {x: lam / n + (1 - lam) * act[x] / z for x in names}

    def fit_all(self, programs, use_log, names, now) -> "DirichletPolicy":
        self.fit(programs)
        self.N = {k: sum(c.values()) for k, c in self.counts.items()}
        self.m = self.base_measure(use_log, list(names), now, self.lam, self.d)
        self._cache = {}
        return self

    def cost(self, prev: str, sym: str, n_symbols: int) -> float:
        key = (prev, sym)
        v = self._cache.get(key)
        if v is None:
            c = self.counts.get(prev)
            an = self.alpha * n_symbols
            m = self.m.get(sym, 1.0 / n_symbols)
            v = self._cache[key] = -math.log(((c[sym] if c else 0) + an * m) / ((self.N.get(prev, 0)) + an))
        return v


LAMS = (0.05, 0.2, 0.5, 1.0)
DS = (0.5, 1.0, 2.0)


def fit_base_measure(certified_by_g: list, use_log: dict, names_by_g: list, g: int, recent: int, window: int = 5):
    """Self-evolved prior: pick (lam, d) maximising the prequential log-likelihood of each of the last `window`
    generations' verified programs under the policy that would have been fitted just before that generation
    (counts from the `recent` programs before it, activation from uses before it). lam = 1 is Medha's policy,
    so the fit can always fall back to it."""
    best, best_ll = (1.0, 0.5), -math.inf
    hs = [h for h in range(max(1, g - window), g) if certified_by_g[h]]
    if not hs:
        return best
    ctx = {}
    for h in hs:
        before = [p for gen in certified_by_g[:h] for p in gen][-recent:]
        past = {x: Counter({t: c for t, c in u.items() if t < h}) for x, u in use_log.items()}
        ctx[h] = (before, past)
    for lam in LAMS:
        for d in DS:
            ll = 0.0
            for h in hs:
                before, past = ctx[h]
                pol = DirichletPolicy(lam, d).fit_all(before, past, names_by_g[h], h)
                n = len(names_by_g[h])
                for p in certified_by_g[h]:
                    prev = "<s>"
                    for x in p:
                        ll -= pol.cost(prev, x, n)
                        prev = x
            if ll > best_ll:
                best, best_ll = (lam, d), ll
    return best


def fit_decay(uses: dict, names_by_g: list, g: int, window: int = 5) -> float:
    """Self-evolved memory: choose d to maximise the likelihood of each recent generation's verified symbol
    uses under the activation computed from uses strictly before it (prequential; no look-ahead)."""
    best, best_ll = 0.5, -math.inf
    for d in DECAYS:
        ll = 0.0
        for h in range(max(1, g - window), g):
            past = {n: {t: c for t, c in u.items() if t < h} for n, u in uses.items()}
            names = names_by_g[h]
            act = ActivationPolicy.activation(past, names, h, d)
            z = sum(act.values()) or 1.0
            for n in names:
                c = uses.get(n, {}).get(h, 0)
                if c:
                    ll += c * math.log(0.99 * act[n] / z + 0.01 / len(names))
        if ll > best_ll:
            best, best_ll = d, ll
    return best


def budget_for(schedule: str, budget: int, g: int, vocab: int) -> int:
    if schedule == "fixed":
        return budget
    kind, val = schedule.split(":")
    if kind == "exp":
        return int(budget * float(val) ** g)
    if kind == "vocab":
        return int(budget * max(1.0, vocab / float(val)))
    raise ValueError(schedule)


def run(seed: int, generations: int, regime: str = "default", schedule: str = "fixed", budget: int = 600,
        recent: int = 30, tasks: int = 30, mine_k: int = 2, probe_cap: int = 6000, K: int = 8, z: float = 1.5,
        policy: str = "bigram", decay: float = 0.5, steady: bool = False, max_len: int = 8, lam: float = 1.0) -> dict:
    """policy: bigram (Medha's: Laplace bigram on the last `recent` programs) | act (ActivationPolicy, fixed decay)
    | act-fit (decay self-fitted each generation) | wb (Witten-Bell with a uniform backoff: the ablation)."""
    world, lib, certified, meter = RegimeWorld(seed, regime, K, z, steady=steady, max_len=max_len), [], [], \
        UnboundednessMeter()
    use_log: dict = defaultdict(Counter)          # symbol name -> {generation: verified uses (admission counts as one)}
    for b0 in BASE:
        use_log[b0.name][0] += 1
    names_by_g, decays, certified_by_g = [], [], []
    prng = random.Random(31_337 + seed)
    probes, evals_by_g, budgets, vocab_by_g, pool_by_g = [], [], [], [], []
    for g in range(generations):
        world.grow(g)
        symbols = BASE + lib
        names_by_g.append([x.name for x in symbols])
        if policy == "bigram":
            pol = BigramPolicy().fit(certified[-recent:])
        elif policy in ("dir", "dir-fit"):
            lam_d = fit_base_measure(certified_by_g, use_log, names_by_g, g, recent) if policy == "dir-fit" \
                else (lam, decay)
            decays.append(list(lam_d))
            pol = DirichletPolicy(*lam_d).fit_all(certified[-recent:], use_log, names_by_g[-1], g)
        else:
            d = fit_decay(use_log, names_by_g, g) if policy == "act-fit" else decay
            decays.append(d)
            pol = ActivationPolicy(d, backoff="uniform" if policy == "wb" else "act").fit_all(
                certified[-recent:], use_log, names_by_g[-1], g)
        # ---- probe (not learning, not charged): cost to find each concept born this generation, alone
        bodies = {s.body for s in symbols}
        for c in [c for c in world.concepts if world.born[c.name] == g]:
            ex = []
            for _ in range(4):
                xs = [prng.randint(-5, 9) for _ in range(prng.randint(3, 7))]
                ex.append((xs, c.fn(list(xs))))
            s = GuidedSearch(4, probe_cap, pol)
            p = s.solve(ex, symbols)
            a, b = world.parents[c.name]
            probes.append({"g": g, "vocab": len(symbols), "pool": len(BASE) + len(world.concepts),
                           "evals": s.evals if p is not None else None,
                           "parents_absorbed": a.body in bodies and b.body in bodies})
        # ---- wake, sleep, sealed: as research/unboundedness_run.py (topk=0, adaptive=False, mine_window=1)
        b_g = budget_for(schedule, budget, g, len(symbols))
        solved, evals, cost_by_len = [], 0, {}
        batch = [world.task() for _ in range(tasks)]
        for ex in batch:
            s = GuidedSearch(4, b_g, pol)
            p = s.solve(ex, symbols)
            evals += s.evals
            if p is not None:
                solved.append(p)
                cost_by_len.setdefault(len(p), []).append(s.evals)
        certified += solved
        certified_by_g.append(solved)
        for p in solved:
            for n in p:
                use_log[n][g] += 1
        names = {x.name for x in symbols}
        pool = [p for p in solved if all(n in names for n in p)]
        new = mine(pool, symbols, mine_k, prefix=f"m{g}_")
        lib += new
        for m in new:
            use_log[m.name][g] += 1
        vocab = len(BASE) + len(lib)
        bits = 0.0
        for m in new:
            parts = m.body
            uses = sum(1 for p in solved for i in range(len(p) - 1)
                       if tuple(b for n in p[i:i + 2] for b in next(x for x in symbols if x.name == n).body) == parts)
            bits += uses * (len(parts) - 1) * math.log2(vocab)
        sealed = [world.task() for _ in range(30)]
        # every sealed task is 1-2 true concepts, so the oracle solves all of them at depth 2; steady worlds use
        # that instead of re-running the oracle's search (its vocabulary grows to 8 + 2G symbols)
        o = len(sealed) if steady else sum(BoundedSearch(2).solve(ex, BASE + world.concepts) is not None for ex in sealed)
        sc = sum(BoundedSearch(2).solve(ex, BASE + lib) is not None for ex in sealed) / max(1, o)
        meter.record(bits, evals, sc, slope(cost_by_len))
        evals_by_g.append(evals)
        budgets.append(b_g)
        vocab_by_g.append(len(symbols))
        pool_by_g.append(len(BASE) + len(world.concepts))
    rep = meter.report(tolerance=0.05, window=3)
    rep["scores"] = [round(c["score"], 3) for c in meter.cycles]
    rep["bits"] = [round(c["bits"], 1) for c in meter.cycles]
    rep.update({"decays": decays, "seed": seed, "evals": evals_by_g, "budgets": budgets, "vocab": vocab_by_g, "pool": pool_by_g,
                "probes": probes})
    return rep


def blocks(scores, size=5):
    return [round(statistics.mean(scores[i:i + size]), 3) for i in range(0, len(scores), size)]


def summarize(reps: list, args: dict) -> dict:
    G = len(reps[0]["scores"])
    score = [statistics.mean(r["scores"][g] for r in reps) for g in range(G)]
    total = statistics.mean(sum(r["evals"]) for r in reps)
    pr = [p for r in reps for p in r["probes"] if p["parents_absorbed"]]
    solved = [p for p in pr if p["evals"] is not None]
    fit = None
    if len(solved) > 10:
        xs = [math.log(p["vocab"]) for p in solved]
        ys = [math.log(max(1, p["evals"])) for p in solved]
        mx, my = statistics.mean(xs), statistics.mean(ys)
        sxx = sum((x - mx) ** 2 for x in xs)
        fit = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else None
    late = [statistics.mean(r["scores"][-5:]) - statistics.mean(r["scores"][5:15]) for r in reps]
    rng = random.Random(0)
    bs = sorted(statistics.mean(rng.choice(late) for _ in late) for _ in range(4000))
    out = {"args": args, "seeds": len(reps), "score_blocks": blocks(score),
           "late_share": round(statistics.mean(score[-5:]), 3),
           "late_minus_early (g5-14), 95% CI": [round(statistics.mean(late), 3), round(bs[100], 3), round(bs[3899], 3)],
           "total_evals_mean": round(total),
           "vocab_end": statistics.mean(r["vocab"][-1] for r in reps),
           "pool_end": statistics.mean(r["pool"][-1] for r in reps),
           "C1_exponent_mean": round(statistics.mean(r["C1_information"]["exponent"] for r in reps
                                                     if r["C1_information"]), 3),
           "C4_r_mean": round(statistics.mean(r["C4_returns"]["r"] for r in reps if r["C4_returns"]), 3),
           "probe_parents_absorbed": round(len(pr) / max(1, sum(len(r["probes"]) for r in reps)), 3),
           "probe_solved_within_cap": round(len(solved) / max(1, len(pr)), 3),
           "probe_cost_exponent_vs_vocab": None if fit is None else round(fit, 3)}
    if reps[0].get("decays"):
        dl = [x for r in reps for x in r["decays"][-10:]]
        if isinstance(dl[0], list):
            out["lam_mean_late"] = round(statistics.mean(x[0] for x in dl), 3)
            out["d_mean_late"] = round(statistics.mean(x[1] for x in dl), 3)
        else:
            out["decay_mean_late"] = round(statistics.mean(dl), 3)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(20)))
    ap.add_argument("--generations", type=int, default=30)
    ap.add_argument("--regime", default="default", choices=["default", "bounded", "power"])
    ap.add_argument("--schedule", default="fixed")
    ap.add_argument("--budget", type=int, default=600)
    ap.add_argument("--recent", type=int, default=30)
    ap.add_argument("--probe-cap", type=int, default=6000)
    ap.add_argument("--K", type=int, default=8)
    ap.add_argument("--z", type=float, default=1.5)
    ap.add_argument("--policy", default="bigram", choices=["bigram", "act", "act-fit", "wb", "dir", "dir-fit"])
    ap.add_argument("--lam", type=float, default=1.0, help="dir: uniform share of the base measure")
    ap.add_argument("--decay", type=float, default=0.5)
    ap.add_argument("--steady", action="store_true", help="exactly 2 new concepts per generation")
    ap.add_argument("--max-len", type=int, default=8)
    ap.add_argument("--mine-k", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summarize", action="store_true", help="re-summarise an existing --out/runs.json")
    a = ap.parse_args()
    if a.summarize:
        reps = json.loads((Path(a.out) / "runs.json").read_text())
        summary = summarize(reps, vars(a))
        (Path(a.out) / "summary.json").write_text(json.dumps(summary, indent=1))
        print(json.dumps(summary))
        return
    reps = [run(s, a.generations, a.regime, a.schedule, a.budget, a.recent, probe_cap=a.probe_cap, K=a.K, z=a.z,
                policy=a.policy, decay=a.decay, steady=a.steady, max_len=a.max_len, mine_k=a.mine_k, lam=a.lam)
            for s in a.seeds]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "runs.json").write_text(json.dumps(reps, default=str))
    summary = summarize(reps, vars(a))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
