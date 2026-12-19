"""More classical baselines from the autocorrelation family: problems 6.3 (second autocorrelation inequality, lower bound)
and 6.4 (signed f, upper bounds (a) and (b)). Exact scorers on hand-computable cases, the safe rounding direction, the
standalone verifiers, the published constructions re-scored, and our certified constructions (if saved)."""

from __future__ import annotations

import importlib.util
import json
import random
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from medha.discovery.problems import PROBLEMS, get
from medha.discovery.problems.second_autocorrelation import certify as certify63
from medha.discovery.problems.second_autocorrelation import decimal_down, exact_q
from medha.discovery.problems.signed_autocorrelation import decimal_up, exact_ratios, int_signed_autoconvolution

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "constructions"
P63, P64A, P64B = get("6.3"), get("6.4a"), get("6.4b")


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "eval" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


V63, V64 = script("verify_6_3"), script("verify_6_4")


def test_registered():
    assert {"6.3", "6.4a", "6.4b"} <= set(PROBLEMS)
    assert P63.direction == "max" and P64A.direction == P64B.direction == "min"


# ---------------------------------------------------------------- 6.3
@pytest.mark.parametrize("a, q", [
    ([1], Fraction(2, 3)),                     # f*f is a triangle: ||.||_2^2 = h^3 * 2/3, ||.||_1 = h^2, ||.||_inf = h
    ([5] * 9, Fraction(2, 3)),                 # the same function on a finer grid
    ([1, 0, 1], Fraction(1, 2)),               # c = 1,0,2,0,1: (2*6 + 0) / (3*4*2)
    ([2, 1], Fraction(43, 54)),                # c = 4,4,1: (2*33 + 20) / (3*9*4)
])
def test_6_3_by_hand(a, q):
    assert certify63(a) == q
    assert V63.exact_bound(a) == q
    assert abs(P63.evaluate([float(x) for x in a]).value - float(q)) < 1e-14


def _q_by_integration(a, sub=400):
    """Q from f*f evaluated at many points by exact overlap lengths, integrated numerically: no knot formula used."""
    n = len(a)
    h = 1.0 / n
    ts = np.linspace(0, 2, 2 * n * sub + 1)
    g = np.zeros_like(ts)
    for i, ai in enumerate(a):
        for j, aj in enumerate(a):
            # overlap of [i h, (i+1) h] with [t - (j+1) h, t - j h]
            lo = np.maximum(i * h, ts - (j + 1) * h)
            hi = np.minimum((i + 1) * h, ts - j * h)
            g += ai * aj * np.clip(hi - lo, 0, None)
    dt = ts[1] - ts[0]
    l2 = np.sum((g[:-1] ** 2 + g[:-1] * g[1:] + g[1:] ** 2) / 3) * dt     # exact for piecewise-linear g on this grid
    l1 = np.sum((g[:-1] + g[1:]) / 2) * dt
    return l2 / (l1 * g.max())


def test_6_3_knot_formula_matches_direct_integration():
    rng = np.random.default_rng(63)
    for n in (3, 7, 12):
        a = rng.uniform(0, 1, n)
        a[rng.random(n) < 0.3] = 0.0
        a[0] = 1.0
        assert abs(_q_by_integration(a.tolist()) - float(exact_q(a.tolist()))) < 1e-9


def test_6_3_repeating_steps_leaves_q_unchanged_exactly():
    rng = random.Random(1)
    for _ in range(5):
        a = [rng.randrange(0, 50) for _ in range(rng.randrange(2, 30))] + [1]
        assert certify63(a) == certify63([x for x in a for _ in range(3)])


def test_6_3_exact_convolution_agrees_with_numpy_on_random_integers():
    from medha.discovery.problems.second_autocorrelation import int_autoconvolution
    rng = random.Random(2)
    for _ in range(10):
        q = [rng.randrange(0, 1 << 20) for _ in range(rng.randrange(1, 300))]
        assert int_autoconvolution(q) == np.convolve(np.array(q, dtype=object), np.array(q, dtype=object)).tolist()


def test_6_3_rounding_is_down_and_tight():
    for a in ([2, 1], [1, 0, 1], [3, 1, 4, 1, 5, 9, 2, 6]):
        r = certify63(a)
        s = decimal_down(r, 12)
        assert Fraction(s) <= r < Fraction(s) + Fraction(1, 10**12)
        assert Fraction(V63.decimal_down(r, 12)) == Fraction(s)
    assert decimal_down(Fraction(2, 3), 4) == "0.6666"              # never 0.6667


def test_6_3_rejects_invalid():
    for bad in ([], [0, 0], [1, -0.1], [1, float("nan")], "abc"):
        assert not P63.evaluate(bad).valid


@pytest.mark.skipif(not (DATA / "ThetaEvolve").is_dir(), reason="third-party ThetaEvolve data is git-ignored (absent in CI)")
def test_6_3_published_constructions_rescore():
    ae2 = json.loads((DATA / "ThetaEvolve/Results/SecondAutoCorrIneq/alphaevolve_v2_50k.json").read_text())[0]["list"]
    r = certify63(ae2)
    assert decimal_down(r, 10) == "0.9610210777"                  # AlphaEvolve V2: 0.961 with 50,000 steps (paper L956)
    assert abs(P63.evaluate(ae2).value - float(r)) < 1e-9
    ae1 = next(e["list"] for e in json.loads((DATA / "ThetaEvolve/Results/SecondAutoCorrIneq/data.json").read_text())
               if e["name"] == "AlphaEvolve-v1")
    assert decimal_down(certify63(ae1), 4) == "0.8962"            # AlphaEvolve V1: 0.8962 (paper L941)
    ttt = json.loads((DATA / "discover/results/mathematics/ttt_ac2_sequence.json").read_text())["sequence"]
    assert abs(P63.evaluate(ttt).value - 0.9591798) < 1e-6        # TTT-Discover: 0.959, below AlphaEvolve V2


# ---------------------------------------------------------------- 6.4
@pytest.mark.parametrize("a, ra, rb", [
    ([1], 2, 2),                                # a constant: f*f is a triangle of height (int f)^2 * 2
    ([1, 1, 1, 1], 2, 2),
    ([1, -1, 1], 18, 18),                       # c = 1,-2,3,-2,1, sum 1: 2*3*3
    ([-3, 2], 48, 36),                          # c = 9,-12,4, sum -1: |min| = 12 beats max = 9
    ([2, 1], Fraction(16, 9), Fraction(16, 9)),  # c = 4,4,1, sum 3: 2*2*4/9
])
def test_6_4_by_hand(a, ra, rb):
    assert exact_ratios(a) == (ra, rb)
    assert V64.exact_bounds(a) == (ra, rb)
    assert abs(P64A.evaluate([float(x) for x in a]).value - float(ra)) < 1e-12
    assert abs(P64B.evaluate([float(x) for x in a]).value - float(rb)) < 1e-12


def test_6_4_knots_attain_the_maximum():
    """f*f evaluated by exact overlap lengths between the knots never exceeds the knot maximum (piecewise linearity)."""
    rng = np.random.default_rng(64)
    a = rng.uniform(-1, 1, 9)
    a[0] += 3
    n = len(a)
    h = 0.5 / n
    best = 0.0
    for t in np.linspace(-0.5, 0.5, 4 * n * 37 + 1):
        g = 0.0
        for i, ai in enumerate(a):            # f on [-1/4 + i h, -1/4 + (i+1) h]; f(t - x) needs t - x in step j
            for j, aj in enumerate(a):
                lo = max(-0.25 + i * h, t + 0.25 - (j + 1) * h)
                hi = min(-0.25 + (i + 1) * h, t + 0.25 - j * h)
                g += ai * aj * max(0.0, hi - lo)
        best = max(best, abs(g))
    ra, _ = exact_ratios(a.tolist())
    assert abs(best / (a.sum() * h) ** 2 - float(ra)) < 1e-9          # the sampled max equals the knot max


def test_6_4_signed_convolution_agrees_with_numpy():
    rng = random.Random(3)
    for _ in range(10):
        q = [rng.randrange(-(1 << 20), 1 << 20) for _ in range(rng.randrange(1, 200))]
        assert int_signed_autoconvolution(q) == np.convolve(np.array(q, dtype=object), np.array(q, dtype=object)).tolist()


def test_6_4_rounding_is_up_and_tight():
    for a in ([2, 1], [-3, 2], [3, -1, 4, 1, -5, 9]):
        for r in exact_ratios(a):
            s = decimal_up(r, 12)
            assert Fraction(s) - Fraction(1, 10**12) < r <= Fraction(s)
            assert V64.decimal_up(r, 12) == s
    assert decimal_up(Fraction(16, 9), 4) == "1.7778"                # never 1.7777


def test_6_4_rejects_invalid():
    for bad in ([], [0, 0], [1, -1], [1, float("inf")]):
        assert not P64A.evaluate(bad).valid and not P64B.evaluate(bad).valid


@pytest.mark.skipif(not (DATA / "ThetaEvolve").is_dir(), reason="third-party ThetaEvolve data is git-ignored (absent in CI)")
def test_6_4_published_constructions_rescore():
    """No AlphaEvolve 6.4 construction is in the repository's data; ThetaEvolve's best (variant (a)) re-scores 1.4930."""
    runs = {e["name"]: e["list"] for e in json.loads((DATA / "ThetaEvolve/Results/ThirdAutoCorrIneq/data.json").read_text())}
    ra, rb = exact_ratios(runs["8B-w_RL@65"])
    assert decimal_up(ra, 6) == "1.493002" and rb <= ra
    assert abs(P64A.evaluate(runs["8B-w_RL@65"]).value - float(ra)) < 1e-12


# ---------------------------------------------------------------- our certified constructions
def _ours(pattern):
    return sorted(DATA.glob(pattern))


@pytest.mark.parametrize("path", _ours("6.3_medha_*.json"), ids=lambda p: p.name)
def test_6_3_our_construction_certifies(path):
    d = json.loads(path.read_text())
    r = V63.exact_bound(d["heights"])
    assert decimal_down(r, 10) == d["certified_lower_bound"]
    assert abs(P63.evaluate([float(x) for x in d["heights"]]).value - float(r)) < 1e-9


@pytest.mark.parametrize("path", _ours("6.4[ab]_medha_*.json"), ids=lambda p: p.name)
def test_6_4_our_construction_certifies(path):
    d = json.loads(path.read_text())
    ra, rb = V64.exact_bounds(d["heights"])
    assert (decimal_up(ra, 10), decimal_up(rb, 10)) == (d["certified_upper_bound_a"], d["certified_upper_bound_b"])
    assert (ra, rb) == exact_ratios(d["heights"])
    assert abs(P64A.evaluate([float(x) for x in d["heights"]]).value - float(ra)) < 1e-9


def test_our_certified_records():
    """6.3 and 6.4(a): our constructions beat the published values (AlphaEvolve V2 0.961021; AlphaEvolve 1.4688)."""
    d3 = json.loads((DATA / "6.3_medha_lbfgs_n126980_int.json").read_text())
    assert Fraction(d3["certified_lower_bound"]) > Fraction("0.9610210778")
    d4 = json.loads((DATA / "6.4a_medha_lbfgs_n1600_int.json").read_text())
    assert Fraction(d4["certified_upper_bound_a"]) < Fraction("1.4688")
