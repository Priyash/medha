"""Problem 6.50 of Georgiev, Gomez-Serrano, Tao and Wagner (2025): max-to-min distance ratios, upper bound.

C_{6.50}(d, n) is the largest constant such that any n distinct points of R^d have max distance >= C * min distance
(paper text L3625-3650; repository problem 50). Any configuration gives the upper bound C(d, n)^2 <= R = max_{i<j}
|x_i - x_j|^2 / min_{i<j} |x_i - x_j|^2. Following the paper, scores are SQUARED ratios: AlphaEvolve improved
C(2, 16)^2 to 12.889266112 and C(3, 14)^2 to 4.165849767 (Cantrell's earlier candidates: about 12.890 and 4.168); the
(3, 14) value "was later improved further" by Berthold (FICO blog, June 2025), whose number is not in the repository data.

Construction: a list of n points, each a list of d finite numbers. Every float is a dyadic rational, so the squared
distances, and hence R, are computed exactly (`certify` returns the Fraction). `evaluate` reports the smallest float
>= R, so a reported score is never better than the exact one.
"""

from __future__ import annotations

import math
from fractions import Fraction

from ..problem import Problem, Score


def _exact_points(points, d: int, n: int) -> list[list[Fraction]]:
    if not isinstance(points, (list, tuple)) or len(points) != n:
        raise ValueError(f"need a list of exactly {n} points")
    out = []
    for x in points:
        if not isinstance(x, (list, tuple)) or len(x) != d:
            raise ValueError(f"every point needs exactly {d} coordinates")
        row = []
        for c in x:
            if isinstance(c, bool) or not isinstance(c, (int, float, Fraction)):
                raise ValueError("coordinates must be numbers")
            if isinstance(c, float) and not math.isfinite(c):
                raise ValueError("coordinates must be finite")
            row.append(Fraction(c))
        out.append(row)
    return out


def squared_distances(points) -> list[Fraction]:
    pts = [[Fraction(c) for c in x] for x in points]
    return [sum((a - b) ** 2 for a, b in zip(pts[i], pts[j])) for i in range(len(pts)) for j in range(i + 1, len(pts))]


def certify(points, d: int, n: int) -> Fraction:
    """max |x_i - x_j|^2 / min |x_i - x_j|^2 as an exact rational. Raises ValueError if invalid (e.g. a repeated point)."""
    sq = squared_distances(_exact_points(points, d, n))
    lo = min(sq)
    if lo == 0:
        raise ValueError("two points coincide")
    return max(sq) / lo


def float_up(r: Fraction) -> float:
    """The smallest float >= r."""
    f = float(r)
    return f if Fraction(f) >= r else math.nextafter(f, math.inf)


class MaxMinRatio650(Problem):
    direction = "min"
    source = ("Georgiev, Gomez-Serrano, Tao, Wagner 2025, Problem 6.50 (squared ratios); Cantrell 2009 (2D and 3D "
              "tables); google-deepmind/alphaevolve_repository_of_problems problem 50")
    RECORDS = {(2, 16): (12.890, 12.889266112), (3, 14): (4.168, 4.165849767)}   # (Cantrell, AlphaEvolve), squared
    # Ours from scratch (scripts/eval/opt_6_50.py, 19 Dec 2026, certified exactly): (2,16) 12.8892299077,
    # (3,14) 4.1657834746 (data/constructions/6.50*_medha_scratch.json). best_known stays the published value.

    def __init__(self, d: int = 2, n: int = 16):
        if (d, n) not in self.RECORDS:
            raise ValueError(f"records are known here only for (d, n) in {sorted(self.RECORDS)}")
        self.d, self.n = d, n
        self.key = "6.50" if (d, n) == (2, 16) else f"6.50d{d}n{n}"
        self.title = f"max/min distance ratio of {n} points in R^{d} (upper bound on C_6.50({d},{n})^2)"
        self.prior_best, self.best_known = self.RECORDS[(d, n)]
        self.hints = (
            "Minimise a smoothed log(max d^2) - log(min d^2) (log-sum-exp over all pairs) with L-BFGS, raising the "
            "sharpness step by step; restart from many random starts, the landscape has many local optima.",
            "Optimal configurations equalise many distances: several pairs at the maximum and many at the minimum.",
        )

    def describe(self) -> str:
        return (
            f"Place {self.n} distinct points in R^{self.d} to make R = (max distance)^2 / (min distance)^2 over all pairs "
            "as small as possible.\n"
            f"A construction is a list of {self.n} points, each a list of {self.d} finite numbers. Its score is exactly R "
            "(the squared ratio; scale, rotation and translation do not matter).")

    def baseline(self) -> list[list[float]]:
        """Points of a small integer grid (no repeats): valid, far from optimal."""
        side = math.ceil(self.n ** (1 / self.d))
        pts = []
        for i in range(side ** self.d):
            pts.append([float((i // side ** k) % side) for k in range(self.d)])
            if len(pts) == self.n:
                break
        return pts

    def evaluate(self, construction) -> Score:
        try:
            r = certify(construction, self.d, self.n)
        except (ValueError, TypeError, OverflowError) as e:
            return Score.invalid(str(e))
        return Score(True, float_up(r), detail={"d": self.d, "n": self.n})


__all__ = ["MaxMinRatio650", "certify", "squared_distances", "float_up"]
