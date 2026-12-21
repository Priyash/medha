"""Problem 6.4 of Georgiev, Gomez-Serrano, Tao and Wagner (2025): the autocorrelation inequality for SIGNED f, upper bounds.

Two constants, for every f: [-1/4, 1/4] -> R (f may take negative values; paper L964-1006):

    (a) max_{|t|<=1/2} |(f*f)(t)| >= C_6.4  (int f)^2      AlphaEvolve: C_6.4  <= 1.4688 (previously 1.4993, [210])
    (b) |max_{|t|<=1/2} (f*f)(t)| >= C'_6.4 (int f)^2      AlphaEvolve: C'_6.4 <= 1.4557 (previously 1.45810, [290])

(a) is problem 4 of the AlphaEvolve repository of problems and ThetaEvolve's "ThirdAutoCorrIneq"; ThetaEvolve's appendix
A.4 explains that AlphaEvolve's 1.4557 used the max without the absolute value, i.e. (b). Trivially both are <= C_6.2.

Construction: n heights a_0..a_{n-1} (any sign, sum != 0) of a step function on n equal intervals of (-1/4, 1/4). f*f is
piecewise linear with knot values h c_k (c = a (*) a, h = 1/(2n)) and 0 at t = +-1/2, so both max f*f and max |f*f| are
attained at knots, and exactly

    R_a(a) = 2n max_k |c_k| / (sum a)^2,        R_b(a) = 2n max_k c_k / (sum a)^2   (max c > 0: sum c = (sum a)^2 > 0).

Every construction bounds both: C_6.4 <= R_a and C'_6.4 <= R_b <= R_a. `certify` computes them exactly from the dyadic
values of the floats (integer autoconvolution by Kronecker substitution), for record claims.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from ..problem import Problem, Score
from .second_autocorrelation import autoconvolution, dyadic_ints

MAX_STEPS = 100_000


def ratios(a) -> tuple[float, float]:
    """(R_a, R_b) in floating point (search loops; certify() for records)."""
    a = np.asarray(a, dtype=np.float64)
    a = a / np.abs(a).max()
    c = autoconvolution(a)
    s2 = a.sum() ** 2
    return float(2 * len(a) * np.abs(c).max() / s2), float(2 * len(a) * c.max() / s2)


def _int_convolve(u: list[int], v: list[int]) -> list[int]:
    """The exact convolution of two equal-length lists of non-negative integers (Kronecker substitution)."""
    n = len(u)
    top = max(max(u), max(v))
    if top == 0:
        return [0] * (2 * n - 1)
    width = (2 * top.bit_length() + n.bit_length() + 8) // 8 + 1
    pack = lambda q: int.from_bytes(b"".join(x.to_bytes(width, "little") for x in q), "little")   # noqa: E731
    raw = (pack(u) * pack(v)).to_bytes(width * (2 * n), "little")
    return [int.from_bytes(raw[i * width:(i + 1) * width], "little") for i in range(2 * n - 1)]


def int_signed_autoconvolution(q: list[int]) -> list[int]:
    """The exact autoconvolution of integers of any sign: q = p - m with p, m >= 0, c = p*p - 2 p*m + m*m."""
    p = [max(x, 0) for x in q]
    m = [max(-x, 0) for x in q]
    pp, pm, mm = _int_convolve(p, p), _int_convolve(p, m), _int_convolve(m, m)
    return [x - 2 * y + z for x, y, z in zip(pp, pm, mm)]


def exact_ratios(heights) -> tuple[Fraction, Fraction]:
    """(R_a, R_b) exactly."""
    q = dyadic_ints(heights)
    s = sum(q)
    if not q or s == 0:
        raise ValueError("the heights must be non-empty with a non-zero sum")
    c = int_signed_autoconvolution(q)
    n = len(q)
    return Fraction(2 * n * max(abs(x) for x in c), s * s), Fraction(2 * n * max(c), s * s)


def certify(construction, variant: str = "a") -> Fraction:
    """R_a (variant "a") or R_b (variant "b") exactly: an upper bound, so round it UP when printing."""
    ra, rb = exact_ratios(list(construction))
    return ra if variant == "a" else rb


def decimal_up(r: Fraction, digits: int) -> str:
    """The smallest decimal with `digits` places that is >= r (an upper bound must never be rounded down)."""
    q = -((-r.numerator * 10**digits) // r.denominator)
    return f"{q // 10**digits}.{q % 10**digits:0{digits}d}"


class SignedAutocorrelation64(Problem):
    direction = "min"
    source = ("Georgiev, Gomez-Serrano, Tao, Wagner 2025, Problem 6.4 (L964-1006); AlphaEvolve repository of problems, "
              "problem 4; ThetaEvolve appendix A.4 (the (a)/(b) mismatch)")
    hints = (
        "Restrict to step functions with n equal steps on (-1/4, 1/4) (AlphaEvolve used 400); negative heights are "
        "allowed and help.",
        "Starting from a good non-negative construction for problem 6.2 is a valid start (C_6.4 <= C_6.2).",
    )

    def __init__(self, variant: str = "a"):
        if variant not in ("a", "b"):
            raise ValueError("variant is 'a' (max |f*f|) or 'b' (max f*f)")
        self.variant = variant
        self.key = "6.4" + variant
        if variant == "a":
            self.title = "signed autocorrelation inequality (a): upper bound on C_6.4, max_t |f*f(t)| / (int f)^2"
            # Matolcsi-Vinuesa [210]; AlphaEvolve 1.4688 (L1003-1006; no construction in the repository's data). Ours, 19 Dec
            # 2026: data/constructions/6.4a_medha_lbfgs_n1600_int.json certifies 1.4666225787 (exact, rounded up). best_known
            # since 21 Dec 2026: 1.451299567136525, the best certificate for the "signed third autocorrelation constant" C_1d
            # (= this variant) in Tao's optimization-constants repository (constants/1d.md, snapshot 19 Dec 2026: [NW2026-1dC],
            # 17 Dec 2026, about 13 million cells, unrefereed, with a replay script). Ours is 1.5e-2 behind.
            self.prior_best, self.best_known = 1.4993, 1.451299567136525
        else:
            self.title = "signed autocorrelation inequality (b): upper bound on C'_6.4, max_t f*f(t) / (int f)^2"
            # [290]; AlphaEvolve 1.4557 (L1003-1006). The Einstein Arena paper (arXiv 2606.10402, Appendix A.5: the same score,
            # 2n max(v*v) / (sum v)^2) reports 1.4523. But max f*f <= max |f*f| for every f, so every certificate for variant
            # (a) also bounds this one (variant (a)'s 1.451299567136525, constants/1d.md, see above). The LIVE Einstein Arena
            # leaderboard for this exact score ("Third Autocorrelation Inequality (Upper Bound)", read 21 Dec 2026 from a
            # screenshot) is lower still: 1.44881 (HouseOfVibe), 1.44885, 1.44911, 1.44912, 1.45081 (5 decimals shown).
            # best_known is 1.44881; a run calls a value a record only below it.
            self.prior_best, self.best_known = 1.45810, 1.44881

    def describe(self) -> str:
        what = "max_t |(f*f)(t)|" if self.variant == "a" else "max_t (f*f)(t)"
        formula = "max(abs(c))" if self.variant == "a" else "max(c)"
        return (
            f"Find a real step function f on (-1/4, 1/4) (negative values allowed) that makes R(f) = {what} / "
            "(integral of f)^2 as small as possible, where f*f is the autoconvolution.\n"
            f"A construction is a list of n finite floats a_0..a_{{n-1}} (1 <= n <= {MAX_STEPS}, sum != 0): the heights of "
            f"f on n equal intervals. With c = np.convolve(a, a), its score is exactly R = 2n * {formula} / sum(a)^2 "
            "(scale does not matter). A constant function scores 2.0.")

    def baseline(self) -> list[float]:
        return [1.0] * 400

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
        top = np.abs(a).max()
        if not top > 0:
            return Score.invalid("the heights are all zero")
        s = (a / top).sum()
        if not math.isfinite(s) or abs(s) < 1e-9 * len(a):
            return Score.invalid("the heights sum to (nearly) zero")
        ra, rb = ratios(a)
        return Score(True, ra if self.variant == "a" else rb,
                     detail={"steps": len(a), "R_a": ra, "R_b": rb, "negative": float(np.count_nonzero(a < 0) / len(a))})


__all__ = ["SignedAutocorrelation64", "ratios", "certify", "exact_ratios", "int_signed_autoconvolution", "decimal_up"]
