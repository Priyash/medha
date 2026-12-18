"""Problem 6.5 of Georgiev, Gomez-Serrano, Tao and Wagner (2025): Erdős's minimum overlap problem, upper bound.

C_{6.5} is the largest constant with  sup_{x in [-2,2]} int_{-1}^{1} f(t) g(x+t) dt >= C  for all f, g: [-1,1] -> [0,1]
with f + g = 1 on [-1,1] and int f = 1, extended by zero outside [-1,1] (paper text L1010-1025; repository problem 5).
Any admissible f gives the upper bound C_{6.5} <= M(f) = sup_x int f(t) (1 - f(x+t)) dt, so the search minimises M.
Known: 0.379005 <= C (White 2022); C <= 0.3809268534330870 (Haugland 2016, 51 steps), 0.380924 (AlphaEvolve, 95 steps),
0.380876 (TTT-Discover, Yuksekgonul et al. Jan 2026, 600 steps; research/paper/discover.pdf Table 2).

Construction: n >= 2 non-negative numbers p_0..p_{n-1} (floats or integers), the heights of a step function on n equal
intervals of [-1, 1] UP TO SCALE: f = p * n / (2 s) with s = sum p, so that int f = 1 exactly. It is admissible iff every
normalised height is <= 1, i.e. n * max(p) <= 2 s. With g = 1 - f on [-1, 1] (zero outside), both are step functions on
the same grid of width w = 2/n, so x -> int f(t) g(x+t) dt is piecewise linear with knots at the multiples of w and its
sup is attained at a knot x = k w, where it equals w * sum_i f_i g_{i+k}. In integers, with q_j = 2s - n p_j >= 0,

    M(p) = max_k sum_i p_i q_{i+k} / (2 s^2)          (sums over i with 0 <= i, i+k < n; k = -(n-1)..n-1)

which `certify` computes exactly (every float is a dyadic rational, so p scales to integers). Checks: a constant p gives
exactly 1/2; Haugland's 51-step function gives 0.3809268534...
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from ..problem import Problem, Score

MAX_STEPS = 20_000
EXACT_MAX_STEPS = 6_000          # certify is O(n^2) big-integer work: about 10 s at n = 6000
DIRECT_MAX_STEPS = 2_048         # np.correlate below this, FFT above


def integer_heights(p) -> list[int]:
    """The heights scaled by one power of two to integers (exact: every float is a dyadic rational)."""
    if all(isinstance(x, int) and not isinstance(x, bool) for x in p):
        return [int(x) for x in p]
    fr = [Fraction(float(x)) for x in p]
    den = max(f.denominator for f in fr)                        # a power of two: every denominator divides it
    return [int(f * den) for f in fr]


def admissible(p) -> bool:
    """n * max(p) <= 2 * sum(p), exactly (the normalised heights lie in [0, 1])."""
    a = integer_heights(p)
    return min(a) >= 0 and sum(a) > 0 and len(a) * max(a) <= 2 * sum(a)


def certify(p) -> Fraction:
    """M(p) as an exact rational, for record claims. Raises ValueError if p is not admissible."""
    a = integer_heights(p)
    n = len(a)
    if n < 2 or n > EXACT_MAX_STEPS:
        raise ValueError(f"exact certification needs 2 <= n <= {EXACT_MAX_STEPS} steps")
    s = sum(a)
    if min(a) < 0 or s <= 0 or n * max(a) > 2 * s:
        raise ValueError("not admissible: heights must be >= 0 with n * max(p) <= 2 * sum(p)")
    q = [2 * s - n * x for x in a]
    best = max(sum(a[i] * q[i + k] for i in range(max(0, -k), min(n, n - k))) for k in range(-(n - 1), n))
    return Fraction(best, 2 * s * s)


def overlap_lags(h: np.ndarray) -> np.ndarray:
    """w * sum_i h_i (1 - h_{i+k}) for every lag k, in floating point, for normalised heights h (mean 1/2)."""
    n = len(h)
    g = 1.0 - h
    if n <= DIRECT_MAX_STEPS:
        c = np.correlate(g, h, mode="full")
    else:
        size = 1 << (2 * n).bit_length()
        c = np.fft.irfft(np.fft.rfft(g, size) * np.conj(np.fft.rfft(h, size)), size)
        c = np.concatenate([c[size - (n - 1):], c[:n]])
    return c * (2.0 / n)


def overlap(p) -> float:
    """M(p) in floating point (search loops; records use certify)."""
    p = np.asarray(p, dtype=np.float64)
    h = p * (len(p) / (2 * p.sum()))
    return float(overlap_lags(h).max())


class ErdosMinimumOverlap65(Problem):
    key = "6.5"
    title = "Erdős minimum overlap problem (upper bound on C_6.5)"
    direction = "min"
    prior_best = 0.3809268534330870          # Haugland 2016 (paper text L1022)
    # TTT-Discover's 600-step function (data/constructions/discover/results/mathematics/ttt_erdos_sequence.json) is
    # worth 0.38087532321... exactly (certify); rounded up here. AlphaEvolve's was 0.380924 (95 steps). 18 Dec 2026.
    # Ours (scripts/eval/opt_6_5.py, 19 Dec 2026): 0.3808728433 certified, n = 2400, STARTING FROM TTT's function
    # (data/constructions/6.5_medha_n2400_from_ttt.json); from scratch only 0.3811244643 (6.5_medha_n1600_scratch.json).
    # best_known stays the published record.
    best_known = 0.3808753233
    source = ("Georgiev, Gomez-Serrano, Tao, Wagner 2025, Problem 6.5; Haugland 2016; TTT-Discover (Yuksekgonul et al. "
              "2026, Table 2); google-deepmind/alphaevolve_repository_of_problems problem 5")
    hints = (
        "Use step functions with n equal steps on [-1, 1]; the sup over shifts is attained at a multiple of the step "
        "width, so the score is exactly the maximum of a discrete cross-correlation.",
        "Haugland's 51-step and AlphaEvolve's 95-step functions are symmetric; TTT-Discover's 600-step record is not.",
        # what our runs taught us (scripts/eval/opt_6_5.py), 18 Dec 2026
        "Repeating every height doubles n without changing the score; the finer function then optimises further.",
        "A smoothed maximum (log-sum-exp) of the lags with the sharpness raised step by step (continuation) works with "
        "L-BFGS; keep f in [0, 1] with int f = 1 via a sigmoid with a shift solved for the mean.",
        "Random starts plateau near 0.3811 (many local optima); polishing a strong published function works far better.",
    )

    def describe(self) -> str:
        return (
            "Find a step function f: [-1, 1] -> [0, 1] with integral 1 that makes M(f) = max_x int f(t) (1 - f(x+t)) dt "
            "as small as possible (1 - f is taken as zero outside [-1, 1]).\n"
            f"A construction is a list of n non-negative numbers p_0..p_(n-1) (2 <= n <= {MAX_STEPS}): the heights of f on "
            "n equal intervals of [-1, 1], up to scale (f = p * n / (2 * sum(p)), so int f = 1). It is valid only if "
            "n * max(p) <= 2 * sum(p) (every height of f is at most 1). With h = p * n / (2 * sum(p)), its score is "
            "exactly M = max(np.correlate(1 - h, h, 'full')) * 2 / n. A constant list scores 0.5.")

    def baseline(self) -> list[float]:
        return [1.0] * 100

    def evaluate(self, construction) -> Score:
        if not isinstance(construction, (list, tuple)) or len(construction) < 2:
            return Score.invalid("not a list of at least 2 numbers")
        if len(construction) > MAX_STEPS:
            return Score.invalid(f"more than {MAX_STEPS} steps")
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in construction):
            return Score.invalid("not a list of numbers")
        p = np.asarray(construction, dtype=np.float64)
        if not np.all(np.isfinite(p)):
            return Score.invalid("heights must be finite numbers")
        if np.any(p < 0):
            return Score.invalid("heights must be non-negative")
        if not p.sum() > 0:
            return Score.invalid("the heights sum to zero")
        if not admissible(construction):
            return Score.invalid("a normalised height exceeds 1 (need n * max(p) <= 2 * sum(p))")
        n = len(p)
        return Score(True, overlap(p), detail={"steps": n, "support": float(np.count_nonzero(p) / n)})


__all__ = ["ErdosMinimumOverlap65", "certify", "overlap", "overlap_lags", "admissible", "integer_heights"]
