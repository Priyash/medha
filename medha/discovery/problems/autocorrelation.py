"""Problem 6.2 of Georgiev, Gomez-Serrano, Tao and Wagner (2025): the autocorrelation inequality, upper bound.

C_{6.2} is the largest constant with  max_{|t|<=1/2} (f*f)(t) >= C (int_{-1/4}^{1/4} f)^2  for every non-negative f
supported on (-1/4, 1/4). Any such f gives the upper bound C_{6.2} <= R(f) = max_t (f*f)(t) / (int f)^2, so the
search minimises R (research/digests/math_discovery_at_scale.md, L733-760 of the paper's text).

Construction: n >= 1 non-negative heights a_0..a_{n-1} of a step function on n equal intervals of (-1/4, 1/4), width
h = 1/(2n). Then f*f is piecewise linear with knots at t_k = -1/2 + (k+1)h, where it equals h * c_k with
c = a (*) a, the discrete autoconvolution. Its maximum is at a knot, so exactly

    R(a) = max_k c_k / (h (sum a)^2) = 2n * max(a (*) a) / (sum a)^2.

Checks: a constant f gives 2; f = (2x + 1/2)^(-1/2) gives pi/2 in the limit (the bound once conjectured optimal).
`certify` recomputes R with exact rational arithmetic, for record claims.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from ..problem import Problem, Score

MAX_STEPS = 2_000_000      # raised from 200,000 on 20 Dec 2026 (published constructions now use 262,144 steps); certification stays exact via verify_6_2.py
EXACT_MAX_STEPS = 4_000
DIRECT_MAX_STEPS = 4_096      # np.convolve below this, FFT above (relative error ~1e-13 at n = 200,000)


def autoconvolution(a: np.ndarray) -> np.ndarray:
    n = len(a)
    if n <= DIRECT_MAX_STEPS:
        return np.convolve(a, a)
    size = 1 << (2 * n - 2).bit_length()
    spec = np.fft.rfft(a, size)
    return np.fft.irfft(spec * spec, size)[: 2 * n - 1]


def ratio(a) -> float:
    a = np.asarray(a, dtype=np.float64)
    return float(2 * len(a) * autoconvolution(a).max() / a.sum() ** 2)


def certify(a) -> Fraction:
    """R(a) exactly: every float is a dyadic rational, so the convolution is computed in integers."""
    if len(a) > EXACT_MAX_STEPS:
        raise ValueError(f"exact certification is implemented up to {EXACT_MAX_STEPS} steps")
    fr = [Fraction(float(x)) for x in a]
    den = max(f.denominator for f in fr)                      # a power of two: every denominator divides it
    ints = [int(f * den) for f in fr]
    n = len(ints)
    best = max(sum(ints[i] * ints[k - i] for i in range(max(0, k - n + 1), min(k, n - 1) + 1)) for k in range(2 * n - 1))
    return Fraction(2 * n * best, sum(ints) ** 2)


class Autocorrelation62(Problem):
    key = "6.2"
    title = "autocorrelation inequality (upper bound on C_6.2)"
    direction = "min"
    # Matolcsi and Vinuesa (2010): their n = 208 construction scores 1.5097202 here, as their paper says (1.50972...).
    # The AlphaEvolve paper quotes it as 1.50992; the source and our exact scorer agree on 1.50972 (16 Dec 2026).
    prior_best = 1.50972
    # the record as of Jan 2026: AlphaEvolve 1.5053 (May 2025), AlphaEvolve V2 1.50317 (its n = 1319 construction scores
    # 1.50316355 here), ThetaEvolve 1.50314 (refining V2), TTT-Discover 1.50286 with 30,000 steps (Yuksekgonul et al.,
    # "Learning to Discover at Test Time", Table 2; research/paper/discover.pdf)
    best_known = 1.5026646134     # willk30 Lean repository (2026); ours: 1.5027571268 certified
    source = "Georgiev, Gomez-Serrano, Tao, Wagner 2025, Problem 6.2"
    hints = (
        "Restrict to step functions with a fixed number n of equal steps on (-1/4, 1/4); n = 10 already beats pi/2, "
        "the records use hundreds of steps or more.",
        "A Newton-type method works well: pick an intelligent direction in which to perturb the heights, then move "
        "optimally along it (AlphaEvolve's best heuristics used cubic backtracking line searches).",
        # what our record runs taught us (docs/RESULTS_6_2.md), 16 Dec 2026
        "With a parametrisation a = x^2 a zero height has zero gradient and can never recover: refill zeros to a small "
        "value before optimising.",
        "Continuation in n works: repeating every height doubles n without changing the score, and the finer function "
        "then optimises further.",
        "A smoothed maximum (log-sum-exp) leaves a bias unless it is sharpened very far (beta up to 1e8).",
        "Local optimisers from a flat start plateau near 1.5062; the record constructions sit in a different basin, so "
        "changing the shape of the starting function matters more than polishing it.",
    )

    def describe(self) -> str:
        return (
            "Find a non-negative step function f on (-1/4, 1/4) that makes R(f) = max_t (f*f)(t) / (integral of f)^2 as "
            "small as possible, where (f*f)(t) is the autoconvolution of f.\n"
            "A construction is a list of n non-negative floats a_0..a_{n-1} (1 <= n <= 2000000): the heights of f on n "
            "equal intervals. Its score is exactly R = 2n * max(np.convolve(a, a)) / sum(a)^2 (scale does not matter). "
            "A constant function scores 2.0.")

    def baseline(self) -> list[float]:
        return [1.0] * 600

    def seed_program(self) -> str:
        """Our L-BFGS search (medha/discovery/seeds/autocorrelation_lbfgs.py): about 1.5062 from scratch."""
        from pathlib import Path

        return (Path(__file__).resolve().parents[1] / "seeds" / "autocorrelation_lbfgs.py").read_text()

    def diagnostics(self, construction) -> str:
        """For the next prompt (evaluate.feedback): where the autoconvolution maximum sits and how flat its top is (the
        best constructions equalise many near-maximal lags), how the mass is spread, n. Floats, not a certificate."""
        a = np.asarray(construction, dtype=np.float64)
        n = len(a)
        a = a / a.max()
        c = autoconvolution(a)
        top = c.max()
        k = int(c.argmax())
        t = lambda j: -0.5 + (j + 1) / (2 * n)                                   # noqa: E731  lag j's knot
        near3 = np.flatnonzero(c >= top * (1 - 1e-3))
        near6 = int(np.count_nonzero(c >= top * (1 - 1e-6)))
        q = np.array_split(a, 4)
        mass = [x.sum() / a.sum() for x in q]
        return (f"n={n}, R={2 * n * top / a.sum() ** 2:.8f}. max of f*f at t={t(k):+.3f} (lag {k} of {2 * n - 2}); "
                f"{len(near3)} lags within 0.1% of the max (t in [{t(near3[0]):+.3f}, {t(near3[-1]):+.3f}]), "
                f"{near6} within 1e-6. Mass by quarter of (-1/4,1/4): " + "/".join(f"{m:.0%}" for m in mass)
                + f"; zero heights {np.count_nonzero(a == 0) / n:.0%}; max/mean height {1 / a.mean():.2f}; "
                f"end heights {a[0]:.2f}, {a[-1]:.2f} (of max 1).")

    def evaluate(self, construction) -> Score:
        if not isinstance(construction, (list, tuple)) or not construction:
            return Score.invalid("not a non-empty list of numbers")
        if len(construction) > MAX_STEPS:
            return Score.invalid(f"more than {MAX_STEPS} steps")
        try:
            a = np.asarray(construction, dtype=np.float64)
        except (TypeError, ValueError):
            return Score.invalid("not a list of numbers")
        if a.ndim != 1 or not np.all(np.isfinite(a)):
            return Score.invalid("heights must be finite numbers")
        if np.any(a < 0):
            return Score.invalid("heights must be non-negative")
        total = a.sum()
        if not total > 0 or not math.isfinite(total):
            return Score.invalid("the heights sum to zero")
        a = a / a.max()                                       # scale-free: keeps the FFT well conditioned
        return Score(True, ratio(a), detail={"steps": len(a), "support": float(np.count_nonzero(a) / len(a))})

    # -------------------------------------------------------------- program grading (medha/discovery/grading.py)
    GRADE_BUDGET_S = 15.0
    GRADE_WORST = 3.0           # an invalid case, and the cap on a valid one (a constant function scores 2)
    grade_noise = 1e-4          # not measured for 6.2 yet: the 6.6 floor
    grade_about = ("minus the mean over the cases of the exact score R reached (R is minimised; an invalid case counts "
                   f"as R = {GRADE_WORST:g})")

    def benchmark(self) -> list:
        """Four fixed small-n starts, the same for every program: the Matolcsi-Vinuesa n = 208 construction, a fixed
        multiplicative perturbation of it, uniform random heights (n = 200), and the inverse square root (n = 100)."""
        import json
        from pathlib import Path

        from ..grading import Case

        mv = [float(x) for x in json.loads((Path(__file__).resolve().parents[3] / "data" / "constructions"
                                            / "6.2_matolcsi_vinuesa_n208.json").read_text())]
        noisy = np.asarray(mv) * np.exp(0.3 * np.random.default_rng(6206).standard_normal(len(mv)))
        rough = np.random.default_rng(6207).uniform(0.2, 1.0, 200)
        x = (np.arange(100) + 0.5) / 200                       # cell midpoints of (0, 1/2), i.e. 2x + 1/2 on (-1/4, 1/4)
        b = self.GRADE_BUDGET_S
        return [Case("mv208", mv, b, 2001, f"Matolcsi-Vinuesa n=208 (R = {ratio(mv):.6f})"),
                Case("mv208_perturbed", noisy.tolist(), b, 2002,
                     "Matolcsi-Vinuesa with every height multiplied by exp(0.3 N(0,1)), fixed draw"),
                Case("random_n200", rough.tolist(), b, 2003, "uniform random heights in [0.2, 1], n=200"),
                Case("invsqrt_n100", (1 / np.sqrt(2 * x)).tolist(), b, 2004, "f = (2x + 1/2)^(-1/2) sampled, n=100")]

    def grade(self, results: list) -> float:
        return -float(np.mean([min(r["value"], self.GRADE_WORST) if r["valid"] else self.GRADE_WORST for r in results]))


__all__ = ["Autocorrelation62", "autoconvolution", "ratio", "certify"]
