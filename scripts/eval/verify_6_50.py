"""Verify an upper bound for problem 6.50 (max/min distance ratio) from a construction file, exactly.

    python scripts/eval/verify_6_50.py data/constructions/6.50_medha_<...>.json

The file is a JSON list of n points in R^d (each a list of d numbers), or a dict with "points". Every float is a dyadic
rational, so the squared distances and the squared ratio R = max_{i<j} |x_i - x_j|^2 / min_{i<j} |x_i - x_j|^2 are
computed exactly as fractions (standard library only, no floating point). Any n distinct points give
C_6.50(d, n)^2 <= R; the printed decimal is rounded UP, so it still follows from the construction.
"""

from __future__ import annotations

import json
import sys
from fractions import Fraction


def exact_ratio_squared(points) -> Fraction:
    if not isinstance(points, list) or len(points) < 2:
        raise ValueError("need a list of at least two points")
    d = len(points[0])
    if d < 1 or any(not isinstance(x, list) or len(x) != d for x in points):
        raise ValueError("every point needs the same number of coordinates")
    pts = [[Fraction(c) for c in x] for x in points]        # exact; raises on nan/inf
    sq = [sum((a - b) ** 2 for a, b in zip(pts[i], pts[j])) for i in range(len(pts)) for j in range(i + 1, len(pts))]
    if min(sq) == 0:
        raise ValueError("two points coincide")
    return max(sq) / min(sq)


def decimal_up(r: Fraction, digits: int) -> str:
    q = -((-r.numerator * 10**digits) // r.denominator)
    return f"{q // 10**digits}.{q % 10**digits:0{digits}d}"


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    d = json.loads(open(sys.argv[1]).read())
    pts = d["points"] if isinstance(d, dict) else d
    r = exact_ratio_squared(pts)
    print(f"n = {len(pts)}, d = {len(pts[0])}")
    print(f"C_6.50(d, n)^2 <= {decimal_up(r, 12)}")
    print(f"exactly a fraction with a {len(str(r.denominator))}-digit denominator: {r.numerator} / {r.denominator}")


if __name__ == "__main__":
    main()
