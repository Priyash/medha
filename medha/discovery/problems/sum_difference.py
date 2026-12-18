"""Problem 6.42 of Georgiev, Gomez-Serrano, Tao and Wagner (2025): more sums than differences, lower bound on C_6.42.

C_{6.42} is the least constant with |A+A|/|A| <= (|A-A|/|A|)^C for every finite non-empty set A of integers (paper
text L2802-2820). Every A with |A| >= 2 gives the lower bound

    C_{6.42} >= R(A) = log(|A+A|/|A|) / log(|A-A|/|A|).

Known: log(59/17)/log(55/17) = 1.059793... from a 17-element set (prior best), <= 2 (Ruzsa); AlphaEvolve 1.1219 with
A = {-159..111} plus 38 extra points, "can likely be improved further with more compute or expert guidance". The set is
in google-deepmind/alphaevolve_repository_of_problems (experiments/sums_differences_problems, "best_list"), copied to
data/constructions/6.42_alphaevolve_published.json.

Scoring: |A|, |A+A| and |A-A| are counted exactly (integers); R is irrational, so the reported value is a certified
LOWER bound: both logarithms are computed with the decimal module at 60 significant digits (correctly rounded), and
the quotient is moved down by 1e-40 and then to the next float below. A record claim compares that number.
R is invariant under x -> kx + c and under Freiman products (A + M*A with M large has |A+A|^2 sums, |A-A|^2
differences and |A|^2 elements), so neither dilating nor tensoring a set changes its score.
"""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

import numpy as np

from ..problem import Problem, Score

MAX_ELEMENTS = 10_000
MAX_SPAN = 10_000_000
CHUNK = 1 << 22                          # pair sums marked per step (memory ~ 32 MB)


def _marked(b: np.ndarray, span: int, sign: int) -> int:
    """|B + B| (sign = +1) or |B - B| (sign = -1) for distinct integers 0 <= b <= span, counted exactly."""
    size = 2 * span + 1
    mark = np.zeros(size, dtype=bool)
    off = 0 if sign > 0 else span
    rows = max(1, CHUNK // len(b))
    other = sign * b
    for i in range(0, len(b), rows):
        mark[(b[i:i + rows, None] + other[None, :]).ravel() + off] = True
    return int(mark.sum())


def counts(A) -> tuple[int, int, int]:
    """(|A|, |A+A|, |A-A|) exactly."""
    a = np.unique(np.asarray(A, dtype=np.int64))
    b = a - a[0]
    span = int(b[-1])
    return len(a), _marked(b, span, +1), _marked(b, span, -1)


def exact_ratio_decimal(n: int, s: int, d: int, digits: int = 60) -> Decimal:
    """log(s/n)/log(d/n) to about `digits` significant digits (every operation correctly rounded)."""
    with localcontext() as ctx:
        ctx.prec = digits
        return (Decimal(s).ln() - Decimal(n).ln()) / (Decimal(d).ln() - Decimal(n).ln())


def certified_lower(n: int, s: int, d: int) -> float:
    """A float <= log(s/n)/log(d/n), rigorously (the decimal error is < 1e-50 relative; we give up 1e-40)."""
    with localcontext() as ctx:
        ctx.prec = 60                                # the default context (28 digits) would round the margin away
        q = exact_ratio_decimal(n, s, d) - Decimal("1e-40")
    f = float(q)                                     # nearest float: may be above q
    while Fraction(f) > Fraction(q):
        f = math.nextafter(f, -math.inf)
    return f


class SumDifference642(Problem):
    key = "6.42"
    title = "more sums than differences: lower bound on C_6.42 = sup log(|A+A|/|A|) / log(|A-A|/|A|)"
    direction = "max"
    prior_best = 1.059793094547246                # log(59/17)/log(55/17) = 1.0597930945472453776, rounded up
    best_known = 1.121935737486045                # AlphaEvolve's set: log(1367/309)/log(1163/309) =
                                                # 1.12193573748604409765..., rounded up (a record must beat it)
    source = ("Georgiev, Gomez-Serrano, Tao, Wagner 2025, Problem 6.42 (L2802-2820): prior best log(59/17)/log(55/17) "
              "from A = {0,1,2,4,5,9,12,13,14,16,17,21,24,25,26,28,29}; current best AlphaEvolve 1.1219 "
              "(set in google-deepmind/alphaevolve_repository_of_problems, experiments/sums_differences_problems)")
    hints = (
        "The AlphaEvolve set is an interval {-159, ..., 111} plus 38 sparse extra points mostly on one side, between 113 "
        "and 386, and one far point -434 (L2814-2819): an interval keeps |A+A| and |A-A| both near 2|A|, and the fringe "
        "points are placed so that they create many new sums but few new differences.",
        "Sets with more sums than differences (MSTD sets) are built from a symmetric core and a carefully chosen "
        "asymmetric fringe; the 17-element prior record is such a set.",
        "The score does not change under x -> k*x + c, nor under Freiman products A + M*A, nor does a union of far-apart "
        "dilated copies beat the better copy; gains must come from the finite structure of A itself.",
        "Compute |A+A| and |A-A| incrementally: keep for every t the number of pairs with a + b = t and with a - b = t; "
        "adding or removing one element changes O(|A|) of these counts, so a local search can try ~1e4 moves per "
        "second (the seed program does this).",
    )

    def describe(self) -> str:
        return (
            "Find a finite set A of integers with many more sums than differences relative to its size, maximising\n"
            "    R(A) = log(|A+A| / |A|) / log(|A-A| / |A|),\n"
            "where A+A = {a+b : a, b in A} and A-A = {a-b : a, b in A}. Every A gives the lower bound C_6.42 >= R(A) for "
            "the least C with |A+A|/|A| <= (|A-A|/|A|)^C for all A (the upper bound 2 is known).\n"
            f"A construction is a list of distinct integers (at least 2, at most {MAX_ELEMENTS}, max - min <= "
            f"{MAX_SPAN}). The three sizes are counted exactly and R is reported rounded down (a certified lower bound). "
            "For example A = {0, 1, 2, 4, 5, 9, 12, 13, 14, 16, 17, 21, 24, 25, 26, 28, 29} has |A+A| = 59 and |A-A| = "
            "55, so R = log(59/17)/log(55/17) = 1.0598.")

    def baseline(self) -> list[int]:
        return [0, 1, 2, 4, 5, 9, 12, 13, 14, 16, 17, 21, 24, 25, 26, 28, 29]   # the prior record (L2812)

    def seed_program(self) -> str:
        return (Path(__file__).resolve().parent / "seeds" / "sum_difference_anneal.py").read_text()

    def evaluate(self, construction) -> Score:
        if not isinstance(construction, (list, tuple)):
            return Score.invalid("not a list of integers")
        if len(construction) < 2:
            return Score.invalid("fewer than 2 elements")
        if len(construction) > MAX_ELEMENTS:
            return Score.invalid(f"more than {MAX_ELEMENTS} elements")
        if any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) for x in construction):
            bad = next(x for x in construction if isinstance(x, bool) or not isinstance(x, (int, np.integer)))
            return Score.invalid(f"elements must be integers: {bad!r}")
        vals = [int(x) for x in construction]
        if len(set(vals)) != len(vals):
            return Score.invalid("repeated elements")
        if max(vals) - min(vals) > MAX_SPAN:
            return Score.invalid(f"max - min exceeds {MAX_SPAN}")
        n, s, d = counts(vals)
        value = certified_lower(n, s, d)
        return Score(True, value, detail={"size": n, "sums": s, "differences": d, "span": max(vals) - min(vals),
                                          "exact": f"log({s}/{n})/log({d}/{n})"})


__all__ = ["SumDifference642", "counts", "certified_lower", "exact_ratio_decimal"]
