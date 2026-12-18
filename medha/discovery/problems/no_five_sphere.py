"""Problem 6.60 of Georgiev, Gomez-Serrano, Tao and Wagner (2025): no five points on a sphere or a plane in [n]^3.

C_{6.60}(n) = max |S| over S in [n]^3 such that no 5 points of S lie on a common sphere or plane (paper text
L3460-3492). Five points p_1..p_5 lie on a sphere or a plane iff the 5x5 determinant with rows
(x, y, z, x^2 + y^2 + z^2, 1) vanishes. Records: PatternBoost [56] 20, 22, 25, 27 for n = 7..10; AlphaEvolve 21, 23,
26, 28 and the first bounds 31 (n = 11) and 33 (n = 12). AlphaEvolve's runs did not see earlier best constructions (a
misplaced EVOLVE-BLOCK marker, noted in the repository notebook), so each run searched from scratch. The sets are in
google-deepmind/alphaevolve_repository_of_problems (experiments/no_5_on_a_sphere), copied to
data/constructions/6.60_alphaevolve_n{7..12}.json.

Construction: a list of distinct integer points [x, y, z] with 0 <= x, y, z < n (the repository's convention; the
problem is translation invariant). The score is |S| if every 5-subset has a non-zero determinant, computed exactly in
int64 (after subtracting one row the 4x4 integer determinant has terms below 4 * 10^12 for n <= 64, no overflow);
otherwise the construction is invalid and the reason names one offending 5-tuple.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np

from ..problem import Problem, Score

MAX_N = 64
CHUNK = 200_000

# AlphaEvolve's published sizes (and PatternBoost's before them; None: no earlier bound)
RECORDS = {7: (20, 21), 8: (22, 23), 9: (25, 26), 10: (27, 28), 11: (None, 31), 12: (None, 33)}


def lift(points) -> np.ndarray:
    P = np.asarray(points, dtype=np.int64).reshape(-1, 3)
    return np.column_stack([P, (P * P).sum(1), np.ones(len(P), dtype=np.int64)])


def det4(M: np.ndarray) -> np.ndarray:
    """Exact determinants of a stack of 4x4 int64 matrices (Laplace expansion along 2x2 minors)."""
    a = M
    s0 = a[:, 0, 0] * a[:, 1, 1] - a[:, 1, 0] * a[:, 0, 1]
    s1 = a[:, 0, 0] * a[:, 1, 2] - a[:, 1, 0] * a[:, 0, 2]
    s2 = a[:, 0, 0] * a[:, 1, 3] - a[:, 1, 0] * a[:, 0, 3]
    s3 = a[:, 0, 1] * a[:, 1, 2] - a[:, 1, 1] * a[:, 0, 2]
    s4 = a[:, 0, 1] * a[:, 1, 3] - a[:, 1, 1] * a[:, 0, 3]
    s5 = a[:, 0, 2] * a[:, 1, 3] - a[:, 1, 2] * a[:, 0, 3]
    c5 = a[:, 2, 2] * a[:, 3, 3] - a[:, 3, 2] * a[:, 2, 3]
    c4 = a[:, 2, 1] * a[:, 3, 3] - a[:, 3, 1] * a[:, 2, 3]
    c3 = a[:, 2, 1] * a[:, 3, 2] - a[:, 3, 1] * a[:, 2, 2]
    c2 = a[:, 2, 0] * a[:, 3, 3] - a[:, 3, 0] * a[:, 2, 3]
    c1 = a[:, 2, 0] * a[:, 3, 2] - a[:, 3, 0] * a[:, 2, 2]
    c0 = a[:, 2, 0] * a[:, 3, 1] - a[:, 3, 0] * a[:, 2, 1]
    return s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0


def degenerate_quintuples(points, stop_at_first: bool = False) -> tuple[int, tuple | None]:
    """The number of 5-subsets on a common sphere or plane, and one example (as index tuple)."""
    W = lift(points)
    m = len(W)
    if m < 5:
        return 0, None
    total, example = 0, None
    combos = itertools.combinations(range(m), 5)
    while True:
        idx = np.fromiter(itertools.chain.from_iterable(itertools.islice(combos, CHUNK)), dtype=np.int64)
        if idx.size == 0:
            break
        idx = idx.reshape(-1, 5)
        rows = W[idx]                                       # (k, 5, 5)
        D = rows[:, 1:, :4] - rows[:, :1, :4]               # subtract the first row; the column of ones vanishes
        zero = det4(D) == 0
        if zero.any():
            total += int(zero.sum())
            if example is None:
                example = tuple(int(i) for i in idx[np.argmax(zero)])
            if stop_at_first:
                break
    return total, example


class NoFiveOnSphere660(Problem):
    key = "6.60"
    direction = "max"
    hints = (
        "AlphaEvolve's gain came from trying many different local search methods (L3490-3492); its runs never saw the "
        "earlier best sets, so the records may be easy to beat from a good start.",
        "For each 4-subset of S, the sphere or plane through it is the integer vector of 4x4 cofactors c with "
        "c . (x, y, z, x^2+y^2+z^2, 1) = 0 on it; a cell can be added iff no such vector vanishes there. Keeping, for "
        "every cell, the count of 4-subsets that block it makes add and remove moves cheap.",
        "Four points of S on one circle or line make every fifth point degenerate, so they can never coexist in a set "
        "of 5 or more.",
        "Symmetric sets (under a reflection or rotation of the cube) shrink the search space, but symmetry also creates "
        "many cospherical 5-tuples; the published sets look unstructured.",
    )

    def __init__(self, n: int = 12):
        if not 3 <= n <= MAX_N:
            raise ValueError(f"n must be in 3..{MAX_N}")
        self.n = n
        self.title = f"no five points on a sphere or a plane in the {n} x {n} x {n} grid (lower bound on C_6.60({n}))"
        prior, best = RECORDS.get(n, (None, None))
        self.prior_best = float("nan") if prior is None else float(prior)
        self.best_known = float("nan") if best is None else float(best)
        self.source = ("Georgiev, Gomez-Serrano, Tao, Wagner 2025, Problem 6.60 (L3460-3492): prior best PatternBoost "
                       "[56] for n <= 10 (none published for n = 11, 12), current best AlphaEvolve; sets in google-"
                       "deepmind/alphaevolve_repository_of_problems (status.json lists 60 as a world record)")

    def describe(self) -> str:
        n = self.n
        return (
            f"Find a large set S of points of the grid {{0, ..., {n - 1}}}^3 such that no five points of S lie on a "
            "common sphere or a common plane. Equivalently, for every five distinct points p_1..p_5 of S the 5x5 "
            "determinant with rows (x_i, y_i, z_i, x_i^2 + y_i^2 + z_i^2, 1) is non-zero.\n"
            f"A construction is a list of distinct integer triples [x, y, z] with 0 <= x, y, z <= {n - 1}. Its score is "
            "the number of points if no five are cospherical or coplanar (checked exactly in integer arithmetic), and "
            "it is invalid otherwise.")

    def baseline(self) -> list[list[int]]:
        return [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]       # four points: nothing to violate

    def seed_program(self) -> str:
        text = (Path(__file__).resolve().parent / "seeds" / "no_five_sphere_local.py").read_text()
        return text.replace("N = 12", f"N = {self.n}", 1)

    def evaluate(self, construction) -> Score:
        if not isinstance(construction, (list, tuple)) or not construction:
            return Score.invalid("not a non-empty list of points")
        if len(construction) > 4 * self.n + 8:                     # C_6.60(n) <= 4n (L3469-3470)
            return Score.invalid(f"more than {4 * self.n + 8} points (the known upper bound is 4n)")
        pts = []
        for p in construction:
            if not isinstance(p, (list, tuple)) or len(p) != 3:
                return Score.invalid(f"not a point [x, y, z]: {p!r}")
            if any(isinstance(c, bool) or not isinstance(c, (int, np.integer)) for c in p):
                return Score.invalid(f"coordinates must be integers: {p!r}")
            q = tuple(int(c) for c in p)
            if not all(0 <= c < self.n for c in q):
                return Score.invalid(f"point {list(q)} is outside the grid {{0..{self.n - 1}}}^3")
            pts.append(q)
        if len(set(pts)) != len(pts):
            return Score.invalid("repeated points")
        bad, example = degenerate_quintuples(pts)
        if bad:
            five = [list(pts[i]) for i in example]
            return Score(False, float("nan"), f"{bad} five-point subsets on a sphere or plane, e.g. {five}",
                         detail={"violations": bad})
        return Score(True, float(len(pts)), detail={"points": len(pts)})


__all__ = ["NoFiveOnSphere660", "degenerate_quintuples", "det4", "lift", "RECORDS"]
