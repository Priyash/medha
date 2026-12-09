"""UnboundednessMeter v2 must be able to fail.

Version 1 passed C1 in 100% of simulated runs even for a frozen learner, called a learner that plateaued by cycle
5 "unbounded so far" in 46% of runs and a saturating one in 99%. These tests drive the meter with simulated
learners using the CAC loop's own rules (windowed solve rates, the reach rule, frontier-novel bits) and require
that frozen and plateauing learners fail while a steadily improving one passes.
"""

import math
import random

from medha.autonomy import UnboundednessMeter


def simulate(level, seed, cycles=20, train=24, sealed=12, band=(0.1, 0.6)):
    """level(t) -> the learner's skill; p(solve at depth d) = sigmoid(2 * (level - d)). Mirrors loop.py."""
    rng, meter, rates = random.Random(seed), UnboundednessMeter(), {}
    best_reach, best_rate = 0, {}

    def rate():
        return {d: sum(v[-20:]) / len(v[-20:]) for d, v in rates.items() if v}

    def reach():
        r, d = rate(), 0
        while r.get(d + 1, 0.0) >= band[1] and len(rates.get(d + 1, ())) >= 5:
            d += 1
        return d

    for t in range(1, cycles + 1):
        p = lambda d: 1 / (1 + math.exp(-2 * (level(t) - d)))  # noqa: E731
        r = rate()
        nxt = min([d for d in range(1, 40) if r.get(d, 0.0) < band[1]])
        pool = sorted({d for d, v in r.items() if band[0] <= v <= band[1]} | {nxt, max(1, nxt - 1)})
        prior = {d: (sum(v[-20:]), len(v[-20:])) for d, v in rates.items()}
        bits, frontier_bits, before = 0.0, {}, dict(best_rate)
        for i in range(train):
            d = pool[i % len(pool)]
            ok = rng.random() < p(d)
            rates.setdefault(d, []).append(int(ok))
            if ok:
                s, n = prior.get(d, (0, 0))
                b = -math.log2((s + 1) / (n + 2))
                bits += b
                if d > best_reach:
                    frontier_bits[d] = frontier_bits.get(d, 0.0) + b
        now = rate()
        novel = sum(b for d, b in frontier_bits.items() if now.get(d, 0.0) > before.get(d, 0.0) + 1e-9)
        for d, v in now.items():
            best_rate[d] = max(best_rate.get(d, 0.0), v)
        score = sum(rng.random() < p(2 + i % 4) for i in range(sealed)) / sealed
        rc = reach()
        best_reach = max(best_reach, rc)
        meter.record(bits, 1000.0, score, None, frontier=rc, novel_bits=novel)
    return meter.report(tolerance=1 / math.sqrt(3 * sealed), window=3)


def share(level, runs=60):
    reps = [simulate(level, s) for s in range(runs)]
    return sum(bool(r["unbounded_so_far"]) for r in reps) / runs, reps


def test_a_frozen_learner_is_never_unbounded():
    rate, reps = share(lambda t: 3.5)
    assert rate <= 0.05, rate
    assert sum(bool(r["C1_information"] and r["C1_information"]["not_summable"]) for r in reps) <= 3


def test_a_learner_that_plateaus_is_caught():
    rate, _ = share(lambda t: min(6.5, 1.0 + t))         # rises to its plateau by cycle 6, flat after
    assert rate <= 0.10, rate
    rate, _ = share(lambda t: 7 - 6 * math.exp(-t / 4))   # saturating (v1: 99%)
    assert rate <= 0.15, rate


def test_a_steadily_improving_learner_passes():
    rate, reps = share(lambda t: 1.0 + 0.45 * t)
    assert rate >= 0.6, rate
    assert all(r["basis"] == {"information": "novel", "capability": "frontier", "compute": "compute"} for r in reps)
    assert all(r["version"] == 2 for r in reps)


def test_block_bootstrap_widens_intervals_on_autocorrelated_series():
    from medha.autonomy.meter import _boot
    rng = random.Random(0)
    xs = list(range(20))
    walk, y = [], 0.0
    for _ in xs:
        y += rng.gauss(0, 1)
        walk.append(y)
    _, lo1, hi1 = _boot(xs, walk, block=1)
    _, lo3, hi3 = _boot(xs, walk, block=3)
    assert hi3 - lo3 > hi1 - lo1
