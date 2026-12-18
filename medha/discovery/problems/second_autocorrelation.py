"""Problem 6.3 of Georgiev, Gomez-Serrano, Tao and Wagner (2025): the second autocorrelation inequality, lower bound.

C_{6.3} is the best constant with  ||f*f||_2^2 <= C ||f*f||_1 ||f*f||_inf  for every non-negative f on R (Hoelder gives
C <= 1). Any non-negative f gives the lower bound C_{6.3} >= Q(f) = ||f*f||_2^2 / (||f*f||_1 ||f*f||_inf), so the search
maximises Q (paper L932-957; AlphaEvolve repository of problems, problem 3; "SecondAutoCorrIneq" in ThetaEvolve and
TTT-Discover).

Construction: n >= 1 non-negative heights a_0..a_{n-1} of a step function on n equal intervals (Q is invariant under
translation and dilation, so the interval does not matter; the sources use (-1/4, 1/4)). With c = a (*) a, f*f is
piecewise linear with knot values 0, h c_0, ..., h c_{2n-2}, 0 at spacing h, so exactly (y = [0, c, 0]):

    ||f*f||_2^2 = (h^3 / 3) sum_i (y_i^2 + y_i y_{i+1} + y_{i+1}^2) = (h^3 / 3) (2 sum c_k^2 + sum c_k c_{k+1})
    ||f*f||_1   = h^2 sum c_k = h^2 (sum a)^2          ||f*f||_inf = h max c_k          (f >= 0, so f*f >= 0)

    Q(a) = (2 sum_k c_k^2 + sum_k c_k c_{k+1}) / (3 sum_k c_k max_k c_k).

This is the formula of the AlphaEvolve notebook's verification cell. Checks: a single step gives 2/3 (f*f a triangle); a
constant f at any n gives the same 2/3. `certify` computes Q exactly (Kronecker substitution: one big-integer product
gives the exact integer autoconvolution), for record claims.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from ..problem import Problem, Score

MAX_STEPS = 400_000
DIRECT_MAX_STEPS = 4_096      # np.convolve below this, FFT above


def autoconvolution(a: np.ndarray) -> np.ndarray:
    n = len(a)
    if n <= DIRECT_MAX_STEPS:
        return np.convolve(a, a)
    size = 1 << (2 * n - 2).bit_length()
    spec = np.fft.rfft(a, size)
    return np.fft.irfft(spec * spec, size)[: 2 * n - 1]


def ratio(a) -> float:
    """Q(a) in floating point (search loops; certify() for records)."""
    a = np.asarray(a, dtype=np.float64)
    a = a / a.max()
    c = np.maximum(autoconvolution(a), 0.0)                  # FFT round-off can leave tiny negatives
    num = 2 * float(c @ c) + float(c[:-1] @ c[1:])
    return num / (3 * float(c.sum()) * float(c.max()))


def dyadic_ints(heights) -> list[int]:
    """The heights scaled by one power of two to integers (exact: every float is a dyadic rational)."""
    if all(isinstance(h, int) and not isinstance(h, bool) for h in heights):
        return list(heights)
    fr = [Fraction(float(x)) for x in heights]
    den = max(f.denominator for f in fr)                     # a power of two: every denominator divides it
    return [int(f * den) for f in fr]


def int_autoconvolution(q: list[int]) -> list[int]:
    """The exact autoconvolution of non-negative integers by Kronecker substitution (one big-integer square)."""
    n = len(q)
    width = (2 * max(q).bit_length() + n.bit_length() + 8) // 8 + 1         # bytes per coefficient, with room
    x = int.from_bytes(b"".join(v.to_bytes(width, "little") for v in q), "little")
    raw = (x * x).to_bytes(width * (2 * n), "little")
    return [int.from_bytes(raw[i * width:(i + 1) * width], "little") for i in range(2 * n - 1)]


def exact_q(heights) -> Fraction:
    q = dyadic_ints(heights)
    if not q or any(v < 0 for v in q) or not any(q):
        raise ValueError("heights must be non-negative and not all zero")
    c = int_autoconvolution(q)
    num = 2 * sum(v * v for v in c) + sum(c[k] * c[k + 1] for k in range(len(c) - 1))
    return Fraction(num, 3 * sum(c) * max(c))


def certify(construction) -> Fraction:
    """Q exactly, as a rational (a lower bound on C_6.3: round it DOWN when printing)."""
    return exact_q(list(construction))


def decimal_down(r: Fraction, digits: int) -> str:
    """The largest decimal with `digits` places that is <= r (a lower bound must never be rounded up)."""
    q = (r.numerator * 10**digits) // r.denominator
    return f"{q // 10**digits}.{q % 10**digits:0{digits}d}"


class SecondAutocorrelation63(Problem):
    key = "6.3"
    title = "second autocorrelation inequality (lower bound on C_6.3 = sup ||f*f||_2^2 / (||f*f||_1 ||f*f||_inf))"
    direction = "max"
    # Matolcsi and Vinuesa (2010) 0.88922 (paper L936). Since: AlphaEvolve 0.8962 (May 2025), Boyer and Li 0.901564,
    # Jaech and Joseph 0.9414 (2399 steps; ThetaEvolve appendix A.3), AlphaEvolve V2 0.961 with 50,000 steps (paper
    # L956; data/constructions/ThetaEvolve/Results/SecondAutoCorrIneq/alphaevolve_v2_50k.json scores 0.9610210 here),
    # TTT-Discover 0.9592 (did not beat it; discover/results/mathematics/ttt_ac2_sequence.json scores 0.9591798).
    # Ours since 19 Dec 2026: data/constructions/6.3_medha_lbfgs_n126980_int.json certifies C >= 0.9613352427 (exact,
    # rounded down): AlphaEvolve V2's construction cropped, doubled twice, re-optimised (scripts/eval/lbfgs_6_3.py).
    prior_best = 0.88922
    best_known = 0.9613352427
    source = ("Georgiev, Gomez-Serrano, Tao, Wagner 2025, Problem 6.3; AlphaEvolve repository of problems, problem 3; "
              "ThetaEvolve and TTT-Discover (Yuksekgonul et al. 2026) Table 2")
    hints = (
        "Restrict to step functions with n equal steps; the record uses 50,000 steps and the paper expects more steps to "
        "help (L956-957).",
        "Gradient-based methods work well for this problem (Boyer and Li; the paper L942-944).",
        "The extremisers are highly irregular (L958-960): f*f should be as flat-topped as possible.",
    )

    def describe(self) -> str:
        return (
            "Find a non-negative step function f that makes Q(f) = ||f*f||_2^2 / (||f*f||_1 ||f*f||_inf) as large as "
            "possible (Q <= 1 always).\n"
            f"A construction is a list of n non-negative floats a_0..a_{{n-1}} (1 <= n <= {MAX_STEPS}): the heights of f "
            "on n equal intervals. With c = np.convolve(a, a), its score is exactly "
            "Q = (2 sum c_k^2 + sum c_k c_{k+1}) / (3 sum c_k max c_k) (scale does not matter). A constant scores 2/3.")

    def baseline(self) -> list[float]:
        return [1.0] * 600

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
        if not a.max() > 0 or not math.isfinite(a.sum()):
            return Score.invalid("the heights are all zero")
        return Score(True, ratio(a), detail={"steps": len(a), "support": float(np.count_nonzero(a) / len(a))})


__all__ = ["SecondAutocorrelation63", "ratio", "certify", "exact_q", "int_autoconvolution", "decimal_down"]
