"""More classical baselines (18 Dec 2026): problem 6.5 (Erdős minimum overlap, upper bound) and problem 6.50 (max/min
distance ratios, squared, upper bound). Exact scorers, the knot argument, rounding direction, the published
constructions in the repository data, the standalone verifiers, and our certified constructions."""

from __future__ import annotations

import importlib.util
import json
import math
import random
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from medha.discovery.problem import SEARCH_ENTRY
from medha.discovery.problems import PROBLEMS, get
from medha.discovery.problems.erdos_overlap import admissible, certify as certify65, overlap
from medha.discovery.problems.max_min_ratio import certify as certify650, float_up

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "constructions"
TTT = DATA / "discover" / "results" / "mathematics" / "ttt_erdos_sequence.json"
P65, P50, P50_3 = get("6.5"), get("6.50"), get("6.50d3n14")


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "eval" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


V65, V650 = _script("verify_6_5"), _script("verify_6_50")

# Haugland 2016 (arXiv:1609.08000), the 51-step symmetric function, as transcribed in TTT-Discover's results folder
HAUGLAND_HALF = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0002938681556273, 0.5952882223921177, 0.7844530825484313,
                 0.8950034338013842, 0.0597964076006748, 0.0189602838469592, 0.7420501628172980, 0.6444559588500921,
                 0.3549040817844764, 0.8762442385073478, 0.5437907313675501, 0.2679640048997296, 0.8518954615823791,
                 0.5211171156914872, 1.0, 0.5506146790047043, 0.9007715390796991, 0.8229000691941086,
                 0.8879541710440111, 0.9315424878319221, 1.0]
HAUGLAND = HAUGLAND_HALF + HAUGLAND_HALF[-2::-1]


# ---------------------------------------------------------------- 6.5: the exact score
def test_a_constant_function_overlaps_exactly_one_half():
    for n in (2, 3, 10, 51):
        assert certify65([1] * n) == Fraction(1, 2) == certify65([0.25] * n)
        assert P65.evaluate([1.0] * n).value == 0.5


def brute_sup(h, samples_per_step=8):
    """sup_x int f(t) (1 - f(x+t)) dt for the step function f = h on n equal steps of [-1, 1], by exact integration of
    piecewise-constant products on a fine grid of shifts x (including points between the knots)."""
    n = len(h)
    w = 2.0 / n
    best = -1.0
    for k in range(-(n - 1) * samples_per_step, (n - 1) * samples_per_step + 1):
        x = k * w / samples_per_step
        # f(t) on [-1 + i w, -1 + (i+1) w]; g(x + t) is a step function in t with breakpoints shifted by x
        edges = sorted(set([-1 + i * w for i in range(n + 1)] + [-1 + i * w - x for i in range(n + 1)]))
        tot = 0.0
        for a, b in zip(edges, edges[1:]):
            a, b = max(a, -1.0), min(b, 1.0)
            if b - a <= 0:
                continue
            mid = (a + b) / 2
            i = min(n - 1, int((mid + 1) // w))             # float noise can put a tiny segment at t = 1
            j = int((mid + x + 1) // w)
            g = 1 - h[j] if 0 <= j < n and -1 <= mid + x <= 1 else 0.0
            tot += h[i] * g * (b - a)
        best = max(best, tot)
    return best


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_sup_over_shifts_is_attained_at_a_knot(seed):
    rng = random.Random(seed)
    n = rng.randint(3, 9)
    p = [rng.random() for _ in range(n)]
    s = sum(p)
    h = [x * n / (2 * s) for x in p]
    if max(h) > 1:                                          # make it admissible
        h = [0.5] * n
        p = h
    assert abs(brute_sup(h) - float(certify65(p))) < 1e-12
    assert abs(overlap(p) - float(certify65(p))) < 1e-14


def test_float_scorer_matches_the_exact_one_on_random_functions():
    rng = np.random.default_rng(7)
    for n in (5, 100, 2500):                                # 2500 uses the FFT path
        h = rng.uniform(0.0, 1.0, n)
        h = h * (n / 2) / h.sum()
        h = np.minimum(h, 1.0)
        if not admissible(h.tolist()):
            continue
        assert abs(P65.evaluate(h.tolist()).value - float(certify65(h.tolist()))) < 1e-12


def test_haugland_reproduces_the_prior_record():
    # the transcribed floats sum to 51/2 - 3.3e-16, so his two heights 1.0 normalise to just above 1 (inadmissible in
    # exact arithmetic); move that deficit onto the tiny height at step 5 to make the sum exactly 51/2
    fr = [Fraction(x) for x in HAUGLAND]
    fr[5] += Fraction(51, 2) - sum(fr)
    den = math.lcm(*(f.denominator for f in fr))
    ints = [int(f * den) for f in fr]
    assert sum(ints) * 2 == 51 * den and not admissible(HAUGLAND) and admissible(ints)
    assert abs(overlap(HAUGLAND) - 0.3809268534330870) < 1e-15
    v = certify65(ints)
    assert abs(float(v) - 0.3809268534330870) < 1e-15 and abs(v - Fraction(P65.prior_best)) < Fraction(1, 10**15)


@pytest.mark.skipif(not TTT.exists(), reason="third-party TTT-Discover data is git-ignored (absent in CI)")
def test_the_ttt_discover_function_certifies_to_the_stated_record():
    seq = json.loads(TTT.read_text())["sequence"]
    v = certify65(seq)
    assert len(seq) == 600 and Fraction(380875, 10**6) < v < Fraction(380876, 10**6)
    assert v <= Fraction(P65.best_known) < v + Fraction(1, 10**10)          # best_known is v rounded up
    assert V65.exact_bound(seq) == v                                        # the standalone verifier agrees


@pytest.mark.parametrize("bad, why", [
    ([1.0], "at least 2"),
    ([1.0, -0.5], "non-negative"),
    ([0.0, 0.0], "sum to zero"),
    ([1.0, float("nan")], "finite"),
    ([1.0, 0.0, 0.0], "exceeds 1"),                         # normalised: 1.5, 0, 0
    (["a", "b"], "numbers"),
    ("1,2", "list"),
    ([True, False], "numbers"),
])
def test_invalid_6_5_constructions_are_refused(bad, why):
    s = P65.evaluate(bad)
    assert not s.valid and why in s.reason
    if isinstance(bad, list) and all(isinstance(x, float) and math.isfinite(x) for x in bad) and len(bad) >= 2:
        with pytest.raises(ValueError):
            certify65(bad)


def test_exact_admissibility_at_the_boundary():
    assert admissible([1, 0])                               # f = 1 on [-1, 0], 0 on [0, 1]: exactly 1 at the max
    assert certify65([1, 0]) == 1                          # shift x = 1 puts f on [-1, 0] over g = 1 on [0, 1]
    assert not admissible([1 + 2**-40, 1 - 2**-40, 0.0, 0.0])
    with pytest.raises(ValueError):
        V65.exact_bound([1 + 2**-40, 1 - 2**-40, 0.0, 0.0])


# ---------------------------------------------------------------- 6.50: the exact score
def test_known_small_configurations():
    assert certify650([[0, 0], [1, 0], [0, 1], [1, 1]], 2, 4) == 2                     # square: C(2,4)^2 = 2
    hexagon = [[0.0, 0.0]] + [[math.cos(k * math.pi / 3), math.sin(k * math.pi / 3)] for k in range(6)]
    assert abs(float(certify650(hexagon, 2, 7)) - 4) < 1e-14                           # C(2,7) = 2 (Bateman-Erdos)
    assert certify650([[0, 0, 0], [1, 1, 0], [1, 0, 1], [0, 1, 1]], 3, 4) == 1         # regular tetrahedron
    assert V650.exact_ratio_squared([[0, 0], [1, 0], [0, 1], [1, 1]]) == 2


@pytest.mark.parametrize("bad, why", [
    ([[0.0, 0.0]] * 16, "coincide"),
    ([[0.0, 0.0]] * 15, "exactly 16"),
    ([[0.0, 0.0, 0.0]] + [[float(i), 0.0] for i in range(1, 16)], "exactly 2"),
    ([[float("nan"), 0.0]] + [[float(i), 0.0] for i in range(1, 16)], "finite"),
    ([["a", 0.0]] + [[float(i), 0.0] for i in range(1, 16)], "numbers"),
    ("points", "exactly 16"),
])
def test_invalid_6_50_constructions_are_refused(bad, why):
    s = P50.evaluate(bad)
    assert not s.valid and why in s.reason


def test_the_reported_ratio_is_never_rounded_down():
    rng = random.Random(3)
    for _ in range(50):
        pts = [[rng.random(), rng.random()] for _ in range(16)]
        exact = certify650(pts, 2, 16)
        v = P50.evaluate(pts).value
        assert Fraction(v) >= exact and Fraction(v) - exact <= Fraction(math.ulp(v))
        assert V650.exact_ratio_squared(pts) == exact
    assert float_up(Fraction(1, 3)) >= Fraction(1, 3) and float_up(Fraction(1, 2)) == 0.5


# ---------------------------------------------------------------- registry
def test_the_problems_are_registered_and_their_prompts_state_the_records():
    assert {"6.5", "6.50", "6.50d3n14"} <= set(PROBLEMS)
    assert (P50.d, P50.n, P50_3.d, P50_3.n) == (2, 16, 3, 14)
    for p in (P65, P50, P50_3):
        block = p.prompt_block()
        assert repr(p.best_known)[:6] in block and SEARCH_ENTRY in block and p.evaluate(p.baseline()).valid
        assert p.direction == "min" and p.better(p.best_known, p.prior_best)
    assert P50.best_known == 12.889266112 and P50_3.best_known == 4.165849767


# ---------------------------------------------------------------- our certified constructions (if any were saved)
SAVED65 = sorted(DATA.glob("6.5_medha_*.json"))
SAVED650 = sorted(DATA.glob("6.50_medha_*.json")) + sorted(DATA.glob("6.50d3n14_medha_*.json"))


@pytest.mark.parametrize("path", SAVED65, ids=[p.name for p in SAVED65])
def test_saved_6_5_constructions_certify_to_their_stated_bound(path):
    d = json.loads(path.read_text())
    v = certify65(d["heights"])
    assert v == Fraction(d["bound"]) == V65.exact_bound(d["heights"])
    assert all(isinstance(x, int) for x in d["heights"]) and P65.evaluate(d["heights"]).valid
    assert v < Fraction(1, 2)                               # far better than a constant (scratch runs need not beat Haugland)
    assert (v < Fraction(P65.prior_best)) == bool(d.get("beats_prior", False))
    assert P65.beats(float(v)) == bool(d.get("beats_record", False))


@pytest.mark.parametrize("path", SAVED650, ids=[p.name for p in SAVED650])
def test_saved_6_50_constructions_certify_to_their_stated_ratio(path):
    d = json.loads(path.read_text())
    p = get(d["problem"])
    v = certify650(d["points"], p.d, p.n)
    assert v == Fraction(d["ratio_squared"]) == V650.exact_ratio_squared(d["points"])
    assert (v < Fraction(p.prior_best)) == bool(d.get("beats_prior", False))     # vs Cantrell's candidate
    assert p.beats(float_up(v)) == bool(d.get("beats_record", False))
