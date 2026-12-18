"""Problems 6.42 (more sums than differences), 6.60 (no five on a sphere) and 6.61 (ring loading): exact scorers, rounding
direction, the published AlphaEvolve constructions, and the seed programs."""

from __future__ import annotations

import itertools
import json
import math
import random
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from medha.core.runner import ProgramRunner
from medha.discovery.problem import SEARCH_ENTRY
from medha.discovery.problems import PROBLEMS, get
from medha.discovery.problems.no_five_sphere import NoFiveOnSphere660, degenerate_quintuples, det4
from medha.discovery.problems.ring_loading import SNAP, alpha_brute, alpha_exact, normalise
from medha.discovery.problems.sum_difference import counts, exact_ratio_decimal

DATA = Path(__file__).resolve().parents[1] / "data" / "constructions"
P42, P60, P61 = get("6.42"), get("6.60"), get("6.61")


def published(name):
    return json.loads((DATA / name).read_text())["construction"]


# ---------------------------------------------------------------- 6.42
@pytest.mark.parametrize("A, n, s, d", [
    ([0, 1], 2, 3, 3),
    ([0, 1, 3], 3, 6, 7),                                    # sums 0,1,2,3,4,6; differences -3..3
    ([5, 7, 11], 3, 6, 7),
    ([0, 1, 2, 4, 5, 9, 12, 13, 14, 16, 17, 21, 24, 25, 26, 28, 29], 17, 59, 55),   # the prior record (L2808-2812)
])
def test_sum_and_difference_counts_by_hand(A, n, s, d):
    assert counts(A) == (n, s, d)
    v = P42.evaluate(A)
    assert v.valid and (v.detail["sums"], v.detail["differences"]) == (s, d)
    assert abs(v.value - math.log(s / n) / math.log(d / n)) < 1e-13


def test_counts_agree_with_python_sets_on_random_sets():
    rng = random.Random(0)
    for _ in range(50):
        A = rng.sample(range(-300, 300), rng.randint(2, 60))
        assert counts(A) == (len(A), len({a + b for a in A for b in A}), len({a - b for a in A for b in A}))


def test_the_6_42_value_is_a_certified_lower_bound():
    for A in ([0, 1], [0, 1, 3], P42.baseline(), published("6.42_alphaevolve_published.json")):
        n, s, d = counts(A)
        exact = exact_ratio_decimal(n, s, d, 80)
        v = P42.evaluate(A).value
        assert Decimal(Fraction(v).numerator) / Decimal(Fraction(v).denominator) <= exact    # never rounded up
        assert exact - Decimal(repr(v)) < Decimal("1e-14")                                   # and barely rounded down
    assert P42.evaluate([0, 1]).value < 1.0                                                  # R = 1 exactly


def test_the_published_6_42_set_scores_1_1219_and_is_the_record():
    A = published("6.42_alphaevolve_published.json")
    v = P42.evaluate(A)
    assert v.valid and (v.detail["size"], v.detail["sums"], v.detail["differences"]) == (309, 1367, 1163)
    assert round(v.value, 4) == 1.1219 and not P42.beats(v.value) and P42.beats(v.value, P42.prior_best)
    assert set(range(-159, 112)) <= set(A)                    # the interval of the paper's description (L2814)
    assert P42.best_known >= float(exact_ratio_decimal(309, 1367, 1163))
    assert not P42.beats(P42.evaluate(P42.baseline()).value, P42.prior_best)


@pytest.mark.parametrize("bad, why", [([3], "fewer than 2"), ([1, 1, 2], "repeated"), ([0, 1.5], "integers"),
                                      ([0, True], "integers"), ("012", "not a list"), ([0, 10**8], "max - min")])
def test_invalid_6_42_constructions_are_refused(bad, why):
    s = P42.evaluate(bad)
    assert not s.valid and why in s.reason


# ---------------------------------------------------------------- 6.60
def test_det4_is_the_exact_determinant():
    M = np.random.default_rng(1).integers(-60, 60, (2000, 4, 4))
    assert np.array_equal(det4(M), np.array([round(np.linalg.det(m)) for m in M.astype(float)], dtype=np.int64))


def frac_det(rows):
    M = [[Fraction(x) for x in r] for r in rows]
    n, det = len(M), Fraction(1)
    for c in range(n):
        piv = next((r for r in range(c, n) if M[r][c] != 0), None)
        if piv is None:
            return Fraction(0)
        if piv != c:
            M[c], M[piv], det = M[piv], M[c], -det
        det *= M[c][c]
        for r in range(c + 1, n):
            f = M[r][c] / M[c][c]
            M[r] = [a - f * b for a, b in zip(M[r], M[c])]
    return det


def test_degenerate_quintuples_agree_with_the_5x5_definition():
    rng = random.Random(2)
    for _ in range(20):
        pts = rng.sample([(x, y, z) for x in range(4) for y in range(4) for z in range(4)], rng.randint(5, 9))
        naive = sum(frac_det([[x, y, z, x * x + y * y + z * z, 1] for x, y, z in q]) == 0
                    for q in itertools.combinations(pts, 5))
        assert degenerate_quintuples(pts)[0] == naive


@pytest.mark.parametrize("pts, ok", [
    ([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], False),   # x^2+y^2+z^2 = x+y+z: one sphere
    ([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [2, 1, 1]], True),
    ([[0, 0, 0], [1, 0, 0], [0, 1, 0], [3, 2, 0], [0, 0, 1]], True),     # four coplanar points are allowed
    ([[0, 0, 0], [1, 0, 0], [0, 1, 0], [3, 2, 0], [5, 1, 0]], False),    # five coplanar points are not
    ([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], False),  # the cube's vertices: one sphere
])
def test_small_6_60_cases_by_hand(pts, ok):
    s = NoFiveOnSphere660(6).evaluate(pts)
    assert s.valid == ok and (s.value == len(pts) if ok else "sphere or plane" in s.reason)


@pytest.mark.parametrize("n, size", [(7, 21), (8, 23), (9, 26), (10, 28), (11, 31), (12, 33)])
def test_the_published_6_60_sets_are_valid_and_match_the_paper(n, size):
    p = NoFiveOnSphere660(n)
    s = p.evaluate(published(f"6.60_alphaevolve_n{n}.json"))
    assert s.valid and s.value == size == p.best_known and not p.beats(s.value)


def test_invalid_6_60_constructions_are_refused():
    pts = published("6.60_alphaevolve_n12.json")
    assert "repeated" in P60.evaluate(pts + [pts[0]]).reason
    assert "outside" in P60.evaluate(pts[:-1] + [[12, 0, 0]]).reason
    assert "integers" in P60.evaluate([[0, 0, 0.5]]).reason
    assert P60.key == "6.60" and P60.n == 12 and P60.best_known == 33


# ---------------------------------------------------------------- 6.61
def test_alpha_by_hand():
    assert alpha_brute([Fraction(1, 2), Fraction(1, 3)], [Fraction(1, 2), Fraction(2, 3)]) == Fraction(1, 6)
    assert alpha_exact([3, 2], [3, 4], 6)[0] == Fraction(1, 6)
    assert P61.evaluate(P61.baseline()).detail["alpha"] == "1/2"


def test_meet_in_the_middle_equals_the_definition_and_its_choice_attains_it():
    rng = random.Random(3)
    for _ in range(60):
        m, den = rng.randint(2, 10), rng.randint(1, 50)
        U = [rng.randint(0, den) for _ in range(m)]
        V = [rng.randint(0, den - u) for u in U]
        a, z = alpha_exact(U, V, den)
        assert a == alpha_brute([Fraction(x, den) for x in U], [Fraction(x, den) for x in V])
        zs = [Fraction(V[i] if z[i] else -U[i], den) for i in range(m)]
        S, P = sum(zs), list(itertools.accumulate(zs))
        assert max(abs(2 * P[k - 1] - S) for k in range(1, m)) == a


def test_appending_a_zero_pair_never_changes_alpha():
    d = published("6.61_alphaevolve_published.json")
    grown = {"den": d["den"], "u": d["u"] + [0], "v": d["v"] + [0]}
    assert P61.evaluate(grown).detail["alpha"] == P61.evaluate(d).detail["alpha"]


def test_the_6_61_value_is_rounded_down_and_floats_are_snapped_down():
    s = P61.evaluate({"den": 3, "u": [1, 2, 1, 1], "v": [2, 1, 1, 2]})
    exact = Fraction(s.detail["alpha"])
    assert Fraction(s.value) <= exact and exact - Fraction(s.value) < Fraction(1, 10**15)
    den, U, V = normalise([[0.3, 0.7], [0.1, 0.2]])
    assert den == SNAP and U[0] == math.floor(Fraction(0.3) * SNAP) and U[0] + V[0] <= SNAP


@pytest.mark.parametrize("bad, why", [
    ({"den": 10, "u": [5, 6], "v": [5, 5]}, "u + v > 1"),
    ({"den": 10, "u": [-1, 2], "v": [5, 5]}, "negative"),
    ({"den": 10, "u": [1], "v": [1]}, "outside 2.."),
    ([[0.1, 0.1]] * 27, "outside 2.."),
    ([[0.6, 0.6], [0.1, 0.1]], "u + v > 1"),
    ({"den": 0, "u": [1, 1], "v": [0, 0]}, "den"),
    ({"den": 10, "u": [1.0, 1], "v": [0, 0]}, "integers"),
    ([[0.1, float("nan")], [0.1, 0.1]], "finite"),
])
def test_invalid_6_61_constructions_are_refused(bad, why):
    s = P61.evaluate(bad)
    assert not s.valid and why in s.reason


def test_the_published_6_61_instance_scores_1_119_and_the_bar_is_47_over_42():
    d = json.loads((DATA / "6.61_alphaevolve_published.json").read_text())
    s = P61.evaluate(d["construction"])
    assert s.valid and s.detail["m"] == 15 and s.detail["alpha"] == d["alpha"] and math.floor(s.value * 1000) == 1119
    floats = P61.evaluate(d["original_floats"])                 # the float list snaps to the same instance
    assert floats.detail["alpha"] == d["alpha"]
    assert P61.beats(s.value, P61.prior_best) and not P61.beats(s.value)
    assert Fraction(P61.best_known) >= Fraction(47, 42) > Fraction(d["alpha"])


# ---------------------------------------------------------------- registry and seed programs
def test_the_new_problems_are_registered_and_their_prompts_state_the_records():
    assert {"6.42", "6.60", "6.61"} <= set(PROBLEMS)
    for p in (P42, P60, P61):
        block = p.prompt_block()
        assert repr(p.best_known)[:6] in block and SEARCH_ENTRY in block and p.evaluate(p.baseline()).valid


@pytest.mark.parametrize("key", ["6.42", "6.60", "6.61"])
def test_each_seed_program_runs_in_the_runner_and_returns_a_valid_construction(key):
    p = get(key)
    out = ProgramRunner().call(p.seed_program(), SEARCH_ENTRY, [p.baseline(), 1.5, 0], budget_s=1.5)
    assert out.ok, out.reason
    s = p.evaluate(out.value)
    assert s.valid, s.reason
    assert not p.better(p.evaluate(p.baseline()).value, s.value)          # never worse than its start
