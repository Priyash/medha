"""Problems 6.6 and 6.59: exact scorers, the published constructions, refused constructions, and the 6.6 cheat."""

import itertools
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from medha.discovery.problems import PROBLEMS, get
from medha.discovery.problems import min_autocorrelation as mac
from medha.discovery.problems.isosceles_grid import IsoscelesGrid659, violations
from medha.discovery.problems.min_autocorrelation import arcsine_heights, exact_ratio, float_ratio

DATA = Path(__file__).resolve().parents[1] / "data" / "constructions"
P66, P659 = get("6.6"), get("6.59")


# ---------------------------------------------------------------- problem 6.59
def naive_isosceles_free(points) -> bool:
    """The repository's own definition, written independently: no ordered (a, b, c) with |ab|^2 = |bc|^2."""
    d2 = lambda p, q: (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2  # noqa: E731
    return not any(d2(a, b) == d2(b, c) for a, b, c in itertools.permutations(points, 3))


def brute_force_max(n: int) -> int:
    cells = list(itertools.product(range(n), repeat=2))
    best = 0
    for mask in range(1, 1 << len(cells)):
        pts = [cells[i] for i in range(len(cells)) if mask >> i & 1]
        if len(pts) > best and naive_isosceles_free(pts):
            best = len(pts)
    return best


def best_score(n: int) -> int:
    prob = IsoscelesGrid659(n)
    cells = [list(c) for c in itertools.product(range(n), repeat=2)]
    return next(r for r in range(len(cells), 0, -1)
                if any(prob.evaluate(list(s)).valid for s in itertools.combinations(cells, r)))


@pytest.mark.parametrize("n,expected", [(1, 1), (2, 2), (3, 4)])
def test_small_grids_match_an_independent_brute_force(n, expected):
    assert brute_force_max(n) == expected
    assert best_score(n) == expected


def test_the_scorer_agrees_with_the_naive_definition_on_random_sets():
    rng = np.random.default_rng(0)
    prob = IsoscelesGrid659(12)
    for _ in range(300):
        k = int(rng.integers(3, 9))
        cells = rng.choice(144, size=k, replace=False)
        pts = [[int(c // 12), int(c % 12)] for c in cells]
        assert prob.evaluate(pts).valid == naive_isosceles_free([tuple(p) for p in pts])


@pytest.mark.parametrize("key,n,size", [("n64", 64, 112), ("n100", 100, 164)])
def test_the_published_alphaevolve_constructions_score_what_the_paper_says(key, n, size):
    pub = json.loads((DATA / "6.59_alphaevolve_published.json").read_text())[key]
    prob = IsoscelesGrid659(n)
    s = prob.evaluate(pub["points"])
    assert s.valid and s.value == size == prob.best_known
    assert not prob.beats(size) and prob.beats(size + 1)


@pytest.mark.parametrize("bad,why", [
    ([], "non-empty"), ([[0, 0], [1, 0], [0, 1]], "isosceles"), ([[0, 0], [1, 1], [2, 2]], "isosceles"),
    ([[0, 0], [0, 0]], "repeated"), ([[0, 0], [100, 3]], "outside"), ([[0, -1]], "outside"),
    ([[0.0, 1.0]], "integers"), ([[True, 1]], "integers"), ([[1, 2, 3]], "point"), ("[[0, 0]]", "list"),
])
def test_invalid_grid_constructions_are_refused_with_a_reason(bad, why):
    s = P659.evaluate(bad)
    assert not s.valid and math.isnan(s.value) and why in s.reason


def test_one_more_point_breaks_the_published_164_and_the_reason_names_a_triple():
    pts = json.loads((DATA / "6.59_alphaevolve_published.json").read_text())["n100"]["points"]
    taken = {tuple(p) for p in pts}
    for cell in [(x, y) for x in range(100) for y in range(100) if (x, y) not in taken][:200]:
        s = P659.evaluate(pts + [list(cell)])
        assert not s.valid and s.detail["violations"] >= 1 and "equidistant" in s.reason
    count, example = violations([[0, 0], [2, 0], [1, 5]])
    assert count == 1 and example[0] == [1, 5]


def test_our_6_59_constructions_are_certified():
    for f in sorted(DATA.glob("6.59_medha_*.json")):
        d = json.loads(f.read_text())
        s = IsoscelesGrid659(d["n"]).evaluate(d["points"])
        assert s.valid and s.value == d["size"] == len(d["points"])


# ---------------------------------------------------------------- problem 6.6
def g_by_overlaps(a, m, t: Fraction) -> Fraction:
    """int f(x) f(x+t) dx by summing exact cell overlaps: independent of the knot formula in the scorer."""
    a = [Fraction(x) for x in a]
    tot = Fraction(0)
    for i, j in itertools.product(range(len(a)), repeat=2):
        lo, hi = max(Fraction(i, m), Fraction(j, m) - t), min(Fraction(i + 1, m), Fraction(j + 1, m) - t)
        if hi > lo:
            tot += a[i] * a[j] * (hi - lo)
    return tot


def test_constant_functions_score_exactly_l_minus_1_over_l_squared():
    assert P66.evaluate(P66.baseline()).value == 0.25
    assert exact_ratio([1, 1], 1) == Fraction(1, 4)
    assert exact_ratio([1.0] * 6, 4) == Fraction(2, 9)            # f = 1 on [0, 3/2]
    assert exact_ratio([7.0] * 12, 4) == Fraction(2, 9)           # scale and resolution do not matter
    assert P66.evaluate({"steps_per_unit": 5, "heights": [1.0] * 4}).value == 0.0   # support shorter than 1


def test_the_knot_formula_is_the_exact_minimum_over_all_t():
    rng = np.random.default_rng(3)
    a, m = [float(x) for x in rng.random(7)], 4
    l1 = Fraction(sum(Fraction(x) for x in a), m)
    grid = [g_by_overlaps(a, m, Fraction(k, 12)) / l1 ** 2 for k in range(13)]        # thirds of every step
    assert min(grid) == exact_ratio(a, m)
    assert float_ratio(a, m) == pytest.approx(float(exact_ratio(a, m)), rel=1e-12)
    assert exact_ratio(a, m) == exact_ratio([0.0, 0.0] + a + [0.0], m)                 # translation invariance
    assert exact_ratio([-x for x in a], m) == exact_ratio(a, m)


def test_the_arcsine_density_scores_near_one_over_pi_and_is_below_the_record():
    """The arcsine density of the 0.37 bound (paper L875), averaged on steps, without the unspecified boundary
    modifications: its autocorrelation decreases to about pi/4 near t = 1, i.e. a ratio near 1/pi."""
    for m in (100, 200):
        s = P66.evaluate({"steps_per_unit": m, "heights": arcsine_heights(m, 1.01)})
        assert s.valid and 1 / math.pi < s.value < 0.34 < P66.best_known


def test_our_6_6_constructions_are_certified():
    for f in sorted(DATA.glob("6.6_medha_*.json")):
        d = json.loads(f.read_text())
        s = P66.evaluate({"steps_per_unit": d["steps_per_unit"], "heights": d["heights"]})
        assert s.valid and s.value == d["score"] and P66.beats(s.value, 0.3793) and s.value <= mac.UPPER_BOUND
        assert s.value <= P66.best_known + 1e-12 or not f.name.startswith("6.6_medha_lbfgs")   # best_known is our best
        assert float(exact_ratio(d["heights"], d["steps_per_unit"])) == s.value


@pytest.mark.parametrize("bad,why", [
    (lambda x: 1.0, "functions"), ("1/sqrt(1-4x^2)", "functions"), ([1.0, 1.0], "dict"),
    ({"steps_per_unit": 1, "heights": [1.0], "t_grid": [0.5]}, "exactly the keys"),
    ({"steps_per_unit": 1.0, "heights": [1.0, 1.0]}, "integer"), ({"steps_per_unit": 0, "heights": [1.0]}, "integer"),
    ({"steps_per_unit": True, "heights": [1.0]}, "integer"), ({"steps_per_unit": 2, "heights": []}, "list"),
    ({"steps_per_unit": 2, "heights": [1.0, float("inf")]}, "bounded"),
    ({"steps_per_unit": 2, "heights": [1.0, float("nan")]}, "finite"),
    ({"steps_per_unit": 2, "heights": [0.0, 0.0]}, "zero"), ({"steps_per_unit": 2, "heights": ["1"]}, "numbers"),
])
def test_invalid_step_functions_are_refused_with_a_reason(bad, why):
    s = P66.evaluate(bad)
    assert not s.valid and math.isnan(s.value) and why in s.reason


def test_the_documented_numerical_integration_cheat_is_refused():
    """The cheat of L891-895: a function that looks good where the scorer samples t and bad in between. Eleven
    spikes at 0, 0.1, ..., 1.0 score an impossible 1.65 when g is sampled at t = 0, 0.1, ..., 0.9 (as a coarse
    evaluator does); the exact scorer looks at every knot and finds g(0.05) = 0."""
    m = 100
    heights = [1.0 if k % 10 == 0 else 0.0 for k in range(101)]
    a = np.array(heights)
    c = np.correlate(a, a, mode="full")[len(a) - 1:]
    coarse = min(m * c[k] / a.sum() ** 2 for k in range(0, 100, 10))
    assert coarse > mac.UPPER_BOUND                                  # "impossibly high"
    s = P66.evaluate({"steps_per_unit": m, "heights": heights})
    assert s.valid and s.value == 0.0


def test_a_score_above_the_proven_upper_bound_is_refused_not_reported(monkeypatch):
    monkeypatch.setattr(mac, "exact_ratio", lambda a, m: Fraction(1, 2))
    s = P66.evaluate({"steps_per_unit": 1, "heights": [1.0, 1.0]})
    assert not s.valid and "upper bound" in s.reason


def test_both_problems_are_registered_with_their_records():
    assert {"6.6", "6.59"} <= set(PROBLEMS)
    assert P66.direction == P659.direction == "max"
    assert (P66.prior_best, P66.best_known, P659.prior_best, P659.best_known) == (0.37, 0.410238427767, 160, 164)
    for p in (P66, P659):
        assert p.evaluate(p.baseline()).valid and p.hints and p.describe()
        assert str(p.best_known) in p.prompt_block()


def test_barnard_steinerberger_construction_reproduces_their_bound_and_the_plain_arcsine_gives_one_over_pi():
    """Their 0.37 (Theorem 2) is the stretched arcsine minus a quarter arcsine bump on [-1/4, 1/4], worth (pi/4)/1.439^2
    ~ 0.3793. The AlphaEvolve paper calls it the arcsine 'with epsilon modifications'; the plain arcsine is worth 1/pi."""
    import numpy as np

    from medha.discovery.problems import get

    p, m = get("6.6"), 400

    def heights(k, bump):
        L = k / m
        e = np.linspace(-L / 2, L / 2, k + 1)
        a = np.diff((L / 2) * np.arcsin(np.clip(2 * e / L, -1, 1)))
        b = np.diff(0.125 * np.arcsin(np.clip(2 * e, -0.5, 0.5))) if bump else 0
        return ((a - b) * m).tolist()

    bs = p.evaluate({"steps_per_unit": m, "heights": heights(m + 1, True)}).value
    plain = p.evaluate({"steps_per_unit": m, "heights": heights(m + 1, False)}).value
    assert 0.378 < bs < 0.3793 and abs(plain - 1 / np.pi) < 0.006


def test_the_lbfgs_construction_certifies_its_bound_exactly():
    """16 Dec 2026: scripts/eval/lbfgs_6_6.py (smoothed minimum, zero-refill, continuation), 3200 steps of width 1/1600 (continuation from 1/50)."""
    import json
    from fractions import Fraction
    from pathlib import Path

    d = json.loads((Path(__file__).resolve().parents[1] / "data/constructions/6.6_medha_lbfgs_m1600.json").read_text())
    a, m = [Fraction(x) for x in d["heights"]], d["steps_per_unit"]
    s = sum(a)
    best = min(sum(a[i] * a[i + k] for i in range(len(a) - k)) * m / (s * s) for k in range(m + 1))
    assert 0.41023842 < float(best) < 0.41077
