"""Problem 6.6 of Georgiev, Gomez-Serrano, Tao and Wagner (2025): the minimum of the autocorrelation, lower bound.

C_{6.6} is the smallest constant with  min_{0<=t<=1} int_R f(x) f(x+t) dx <= C ||f||_{L^1}^2  for every f in L^1(R).
Barnard and Steinerberger proved 0.37 <= C_{6.6} <= 0.411; the lower bound comes from an arcsine density (paper text
L855-878). Any f gives the lower bound C_{6.6} >= R(f) = min_{0<=t<=1} g(t) / ||f||_1^2 with g(t) = int f(x) f(x+t) dx,
so the search maximises R.

Construction: an integer m >= 1 (steps per unit length) and n real heights a_0..a_{n-1}: f = a_i on [i/m, (i+1)/m).
These are the "bounded step functions with fixed step sizes" the paper recommends (L897-898). With h = 1/m,
g(k h + s) = (h - s) c_k + s c_{k+1} for 0 <= s <= h, where c_k = sum_i a_i a_{i+k}: g is piecewise linear with knots at
the multiples of h, and t = 1 is the knot k = m. So the minimum over [0, 1] is attained at a knot, and exactly

    R(a, m) = h min_{0<=k<=m} c_k / (h sum|a_i|)^2 = m * min_{k=0..m} c_k / (sum |a_i|)^2.

The documented cheat (L891-895): AlphaEvolve proposed arbitrary functions and exploited the numerical integration in its
scorer to reach "impossibly high scores". Three guards make that impossible here:
  1. only step functions are accepted (a callable, a formula or a sample table is refused);
  2. no integral is approximated: every heights is a dyadic rational, so R is computed exactly in integer arithmetic over
     every knot k = 0..m, and nothing can hide between sample points of t;
  3. a score above the proven upper bound 0.411 is refused as a scorer failure rather than reported.
Checks: f = 1 on [0, 2] (m = 1, heights [1, 1]) gives exactly 1/4; support shorter than 1 gives 0.
"""

from __future__ import annotations

import json
import math
from fractions import Fraction

import numpy as np

from ..problem import Problem, Score

MAX_STEPS = 20_000
MAX_STEPS_PER_UNIT = 20_000      # raised from 5,000 on 18 Dec 2026: the exact scorer costs ~5 s at m = 10,000; resolution gains ~1/m
UPPER_BOUND = 0.411           # Barnard and Steinerberger (paper L865): no f can score above it


def _dyadic_ints(heights) -> list[int]:
    """The heights scaled by one power of two to integers (exact: every float is a dyadic rational)."""
    fr = [Fraction(float(x)) for x in heights]
    den = max(f.denominator for f in fr)                       # a power of two: every denominator divides it
    return [int(f * den) for f in fr]


def exact_ratio(heights, m: int) -> Fraction:
    """R(a, m) as an exact rational: m * min_{k=0..m} c_k / (sum |a|)^2."""
    a = _dyadic_ints(heights)
    n = len(a)
    l1 = sum(abs(x) for x in a)
    if l1 == 0:
        raise ValueError("the heights are all zero")
    arr = np.array(a, dtype=object)
    best = None
    for k in range(m + 1):
        c = int(arr[: n - k].dot(arr[k:])) if k < n else 0
        if best is None or c < best:
            best = c
    return Fraction(m * best, l1 * l1)


def certify(construction) -> Fraction:
    """The exact score of a construction {"steps_per_unit": m, "heights": [...]}, for record claims (run reports)."""
    if not isinstance(construction, dict) or set(construction) != {"steps_per_unit", "heights"}:
        raise ValueError("not a 6.6 construction")
    return exact_ratio(construction["heights"], int(construction["steps_per_unit"]))


def float_ratio(heights, m: int) -> float:
    """The same quantity in floating point, for search loops (not for records: use exact_ratio)."""
    a = np.asarray(heights, dtype=np.float64)
    n = len(a)
    c = np.correlate(a, a, mode="full")[n - 1:]               # c[k] = sum_i a_i a_{i+k}, k = 0..n-1
    lags = c[: m + 1] if m < n else np.concatenate([c, np.zeros(m + 1 - n)])
    return float(m * lags.min() / np.abs(a).sum() ** 2)


def arcsine_heights(m: int, support: float) -> list[float]:
    """The arcsine density 1/sqrt(1 - 4x^2) on (-1/2, 1/2), dilated to length `support` and averaged on each step of
    width 1/m: the Barnard-Steinerberger construction as a bounded step function (the cell averages are bounded)."""
    n = int(math.ceil(support * m))
    edges = (np.arange(n + 1) / m - support / 2) / support      # cell edges mapped back to (-1/2, 1/2)
    edges = np.clip(edges, -0.5, 0.5)
    prim = 0.5 * np.arcsin(2 * edges)                           # an antiderivative of 1/sqrt(1 - 4x^2)
    return list(np.diff(prim) * m)


class MinAutocorrelation66(Problem):
    key = "6.6"
    title = "minimum of the autocorrelation over 0 <= t <= 1 (lower bound on C_6.6)"
    direction = "max"
    # Barnard and Steinerberger (2020), Theorem 2: 0.37 <= C <= 0.411. Their construction (the stretched arcsine minus a
    # quarter arcsine bump on [-1/4, 1/4]) is worth (pi/4)/1.439^2 = 0.3793; our scorer gives 0.37878 for it at 400 steps
    # per unit. The AlphaEvolve paper describes it as the plain arcsine, which is worth only 1/pi (16 Dec 2026).
    # The best known value is ours (docs/RESULTS_6_6.md): data/constructions/6.6_medha_lbfgs_m10000.json, certified exactly,
    # rounded down. Until 18 Dec 2026 this said 0.3793, so prompts stated a stale record and beats_record was trivially true.
    prior_best = 0.37
    best_known = 0.4103779773     # Chen and Gu, arXiv 2610.18888 (Oct 2026); ours: 0.410357581028 certified (point-mass refinement)
    source = ("Georgiev, Gomez-Serrano, Tao, Wagner 2025, Problem 6.6; Barnard and Steinerberger (0.37 <= C <= 0.411); "
              "google-deepmind/alphaevolve_repository_of_problems status.json")
    hints = (
        "Search over bounded step functions with a fixed step size (m steps per unit length), the setup that improved "
        "every other bound in the paper's autocorrelation section (L897-898).",
        "The lower bound 0.37 came from an arcsine density 1/sqrt(1 - 4x^2) on (-1/2, 1/2), with small modifications "
        "near the boundary; its support must be a little longer than 1, or g(1) collapses (L875-876).",
    )

    def describe(self) -> str:
        return (
            "Find a function f that makes R(f) = min_{0<=t<=1} int f(x) f(x+t) dx / (int |f|)^2 as large as possible.\n"
            "A construction is a dict {\"steps_per_unit\": m, \"heights\": [a_0, ..., a_{n-1}]} with an integer "
            f"1 <= m <= {MAX_STEPS_PER_UNIT} and 1 <= n <= {MAX_STEPS} finite real heights: f = a_i on [i/m, (i+1)/m). "
            "Its score is exactly R = m * min_{k=0..m} c_k / (sum |a_i|)^2 with c_k = sum_i a_i a_{i+k} (scale does not "
            "matter). f = 1 on [0, 2] ({\"steps_per_unit\": 1, \"heights\": [1, 1]}) scores 0.25; a support shorter "
            "than 1 scores 0.")

    def baseline(self) -> dict:
        return {"steps_per_unit": 1, "heights": [1.0, 1.0]}

    def seed_program(self) -> str:
        """Our L-BFGS search with continuation in m (medha/discovery/seeds/min_autocorrelation_lbfgs.py)."""
        from pathlib import Path

        return (Path(__file__).resolve().parents[1] / "seeds" / "min_autocorrelation_lbfgs.py").read_text()

    # the upper bound the diagnostics measure the gap to (as given in the proposal-quality brief, 18 Dec 2026; the
    # scorer's own guard stays UPPER_BOUND = 0.411, Barnard and Steinerberger)
    DIAGNOSTIC_UPPER = 0.4107675

    def diagnostics(self, construction) -> str:
        """For the next prompt (evaluate.feedback): which lags attain the minimum (the best constructions equalise g over
        most of [0, 1]), whether t = 1 binds, support, m, mass spread, the gap to the upper bound. Floats, not a
        certificate (certify() is exact)."""
        m, a = int(construction["steps_per_unit"]), np.asarray(construction["heights"], dtype=np.float64)
        n = len(a)
        if n > 2048:
            size = 1 << (2 * n - 1).bit_length()
            spec = np.fft.rfft(a, size)
            c = np.fft.irfft(spec * np.conj(spec), size)[:n]
        else:
            c = np.correlate(a, a, mode="full")[n - 1:]
        lags = c[: m + 1] if m < n else np.concatenate([c, np.zeros(m + 1 - n)])
        r = m * lags / np.abs(a).sum() ** 2
        lo = float(r.min())
        k = int(r.argmin())
        tol = 1e-6 * max(abs(lo), 1e-300)
        at = np.flatnonzero(r <= lo + tol)
        near3 = int(np.count_nonzero(r <= lo + 1e-3 * max(abs(lo), 1e-300)))
        shown = ", ".join(f"{j / m:.3f}" for j in at[:6]) + (" ..." if len(at) > 6 else "")
        q = np.array_split(np.abs(a), 4)
        mass = [x.sum() / np.abs(a).sum() for x in q]
        return (f"m={m}, n={n} (support {n / m:.3f}), R={lo:.10f} (float). min of g at t={k / m:.3f} (k={k}); "
                f"{len(at)} of {m + 1} lags within 1e-6 of the min (t = {shown}), {near3} within 1e-3; t=1 "
                f"{'binds' if r[m] <= lo + tol else f'does not bind (r(1)/R-1={r[m] / lo - 1:.1e})' if lo > 0 else 'n/a'}"
                f". Negative steps {int(np.count_nonzero(a < 0))}. Mass by quarter of the support: "
                + "/".join(f"{x:.0%}" for x in mass)
                + f". Gap to the proved upper bound {self.DIAGNOSTIC_UPPER}: {self.DIAGNOSTIC_UPPER - lo:.3e}.")

    def evaluate(self, construction) -> Score:
        if callable(construction) or isinstance(construction, str):
            return Score.invalid("functions and formulas are refused: give a step function (steps_per_unit, heights)")
        if not isinstance(construction, dict) or set(construction) != {"steps_per_unit", "heights"}:
            return Score.invalid("expected a dict with exactly the keys 'steps_per_unit' and 'heights'")
        m, heights = construction["steps_per_unit"], construction["heights"]
        if isinstance(m, bool) or not isinstance(m, (int, np.integer)) or not 1 <= m <= MAX_STEPS_PER_UNIT:
            return Score.invalid(f"steps_per_unit must be an integer in [1, {MAX_STEPS_PER_UNIT}]")
        m = int(m)
        if not isinstance(heights, (list, tuple, np.ndarray)) or not 1 <= len(heights) <= MAX_STEPS:
            return Score.invalid(f"heights must be a list of 1..{MAX_STEPS} numbers")
        if any(isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)) for x in heights):
            return Score.invalid("heights must be numbers")
        a = np.asarray(heights, dtype=np.float64)
        if a.ndim != 1 or not np.all(np.isfinite(a)):
            return Score.invalid("heights must be finite numbers (f must be bounded)")
        if not np.any(a != 0):
            return Score.invalid("the heights are all zero")
        value = float(exact_ratio(a, m))                       # the heights exactly as given (R is scale-free)
        if value > UPPER_BOUND:
            return Score.invalid(f"score {value} exceeds the proven upper bound {UPPER_BOUND}: scorer failure")
        return Score(True, value, detail={"steps": len(a), "steps_per_unit": m, "support": len(a) / m,
                                          "negative_steps": int(np.count_nonzero(a < 0))})

    # -------------------------------------------------------------- program grading (medha/discovery/grading.py)
    GRADE_BUDGET_S = 15.0
    # two evaluation seeds of the seed program differ by ~4.6e-5 after 30 s (results/investigate/llm_loop, 18 Dec 2026);
    # the grade is a mean over 4 shorter cases, so the floor is set a little above that
    grade_noise = 1e-4
    grade_about = "the mean over the cases of the exact score R reached (an invalid case counts as R = 0)"

    def benchmark(self) -> list:
        """Four fixed starts at moderate resolution, the same for every program: our m = 100 construction, a fixed
        multiplicative perturbation of it, a coarse random step function (m = 64), and the arcsine density (m = 50)."""
        from pathlib import Path

        from ..grading import Case

        d = json.loads((Path(__file__).resolve().parents[3] / "data" / "constructions" / "6.6_medha_m100.json").read_text())
        m100 = {"steps_per_unit": int(d["steps_per_unit"]), "heights": [float(x) for x in d["heights"]]}
        rng = np.random.default_rng(6606)
        noisy = np.asarray(m100["heights"]) * np.exp(0.3 * rng.standard_normal(len(m100["heights"])))
        rough = np.random.default_rng(6607).uniform(0.2, 1.0, 80)
        b = self.GRADE_BUDGET_S
        return [Case("m100", m100, b, 1001, f"our m=100 construction (R = {d['score']:.6f})"),
                Case("m100_perturbed", {"steps_per_unit": 100, "heights": noisy.tolist()}, b, 1002,
                     "the m=100 construction with every height multiplied by exp(0.3 N(0,1)), fixed draw"),
                Case("random_m64", {"steps_per_unit": 64, "heights": rough.tolist()}, b, 1003,
                     "uniform random heights in [0.2, 1] on 80 steps of width 1/64 (support 1.25)"),
                Case("arcsine_m50", {"steps_per_unit": 50, "heights": arcsine_heights(50, 1.2)}, b, 1004,
                     "the arcsine density on support 1.2, m=50")]

    def grade(self, results: list) -> float:
        return float(np.mean([r["value"] if r["valid"] else 0.0 for r in results]))


__all__ = ["MinAutocorrelation66", "exact_ratio", "certify", "float_ratio", "arcsine_heights", "UPPER_BOUND"]
