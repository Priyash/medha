"""Problem 6.59 of Georgiev, Gomez-Serrano, Tao and Wagner (2025): large subsets of the grid with no isosceles triangle.

C_{6.59}(n) = max |S| over S in [n]^2 such that a, b, c in S distinct implies |a - b| != |b - c|: no point is
equidistant from two others, so flat "triangles" (b the midpoint of a and c) are forbidden too (paper text L3432-3438).
Records: on the 64 x 64 grid PatternBoost (Charton, Ellenberg, Wagner, Williamson) found 110 and AlphaEvolve 112, the
conjectured value; on the 100 x 100 grid 160 and then 164, which the authors "believe is still not optimal"
(L3445-3456). Both AlphaEvolve sets are in google-deepmind/alphaevolve_repository_of_problems (Apache-2.0),
experiments/subsets_of_the_grid_with_no_isosceles_triangles, copied to data/constructions/6.59_alphaevolve_published.json.

Construction: a list of distinct integer points [x, y] with 0 <= x, y < n (the repository's convention). The score is
|S| if no isosceles triple exists, computed exactly with integer squared distances; otherwise the construction is
invalid and the reason names one offending triple.
"""

from __future__ import annotations

import numpy as np

from ..problem import Problem, Score

MAX_POINTS = 5_000


def squared_distances(points: np.ndarray) -> np.ndarray:
    d = points[:, None, :] - points[None, :, :]
    return (d * d).sum(-1)


def violations(points) -> tuple[int, tuple | None]:
    """The number of (apex, unordered base pair) with |apex - b1| = |apex - b2|, and one example (apex, b1, b2)."""
    P = np.asarray(points, dtype=np.int64).reshape(-1, 2)
    D = squared_distances(P)
    total, example = 0, None
    for i in range(len(P)):
        row = np.delete(D[i], i)
        vals, counts = np.unique(row, return_counts=True)
        dup = counts > 1
        if dup.any():
            total += int((counts[dup] * (counts[dup] - 1) // 2).sum())
            if example is None:
                others = np.delete(np.arange(len(P)), i)
                j, k = others[np.nonzero(row == vals[dup][0])[0][:2]]
                example = (P[i].tolist(), P[j].tolist(), P[k].tolist())
    return total, example


class IsoscelesGrid659(Problem):
    key = "6.59"
    direction = "max"
    hints = (
        "The best constructions are close to four-fold symmetric: symmetric under two reflections, about a horizontal "
        "and a vertical axis, which may meet off the centre of the grid by 0.5 in one direction (paper L3451-3453; "
        "the repository prompt).",
        "Most points lie near the edges of the grid; very few are near the middle, so a large central area can be "
        "excluded from the search (L3453-3454).",
        "Local search starting from the best known construction, which may be stuck in a local maximum.",
    )

    def __init__(self, n: int = 100):
        self.n = n
        self.title = f"subsets of the {n} x {n} grid with no isosceles triangle (lower bound on C_6.59({n}))"
        records = {64: (110.0, 112.0), 100: (160.0, 164.0)}
        self.prior_best, self.best_known = records.get(n, (float("nan"), float("nan")))
        self.source = ("Georgiev, Gomez-Serrano, Tao, Wagner 2025, Problem 6.59 (L3445-3456): prior best PatternBoost "
                       "[56], current best AlphaEvolve; constructions in google-deepmind/"
                       "alphaevolve_repository_of_problems (status.json lists 59 as a world record)")

    def describe(self) -> str:
        n = self.n
        return (
            f"Find a large set S of points of the {n} x {n} grid such that no point of S is at the same distance from "
            "two other points of S (no isosceles triangle, and no point that is the midpoint of two others).\n"
            f"A construction is a list of distinct integer pairs [x, y] with 0 <= x, y <= {n - 1}. Its score is the "
            "number of points if the set has no isosceles triple (checked exactly with integer squared distances "
            "(x1-x2)^2 + (y1-y2)^2), and it is invalid otherwise.")

    def baseline(self) -> list[list[int]]:
        return [[0, 0], [0, 1], [self.n - 1, 2]]                 # three points, no isosceles triple (n >= 3)

    def evaluate(self, construction) -> Score:
        if not isinstance(construction, (list, tuple)) or not construction:
            return Score.invalid("not a non-empty list of points")
        if len(construction) > MAX_POINTS:
            return Score.invalid(f"more than {MAX_POINTS} points")
        pts = []
        for p in construction:
            if not isinstance(p, (list, tuple)) or len(p) != 2:
                return Score.invalid(f"not a point [x, y]: {p!r}")
            if any(isinstance(c, bool) or not isinstance(c, (int, np.integer)) for c in p):
                return Score.invalid(f"coordinates must be integers: {p!r}")
            x, y = int(p[0]), int(p[1])
            if not (0 <= x < self.n and 0 <= y < self.n):
                return Score.invalid(f"point {[x, y]} is outside the {self.n} x {self.n} grid")
            pts.append((x, y))
        if len(set(pts)) != len(pts):
            return Score.invalid("repeated points")
        bad, example = violations(pts)
        if bad:
            a, b, c = example
            return Score(False, float("nan"), f"{bad} isosceles triples, e.g. {a} is equidistant from {b} and {c}",
                         detail={"violations": bad})
        P = np.array(pts)
        edge = np.minimum(np.minimum(P[:, 0], self.n - 1 - P[:, 0]), np.minimum(P[:, 1], self.n - 1 - P[:, 1]))
        return Score(True, float(len(pts)), detail={"points": len(pts), "median_edge_distance": float(np.median(edge))})


__all__ = ["IsoscelesGrid659", "violations", "squared_distances"]
