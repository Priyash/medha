"""Verify a lower bound for problem 6.6 from a step-function construction, exactly.

    python scripts/eval/verify_6_6.py data/constructions/6.6_medha_m100.json

C_6.6 is the smallest constant with  min over 0 <= t <= 1 of ∫ f(x) f(x+t) dx  <=  C ||f||_1^2  for every f in L^1(R)
(Georgiev, Gomez-Serrano, Tao, Wagner 2025, Problem 6.6). Any f certifies C >= min_t g(t) / ||f||_1^2, where g is the
autocorrelation of f.

The file holds {"steps_per_unit": m, "heights": [...]}: f = sum_i a_i 1[i/m, (i+1)/m). Two exact computations, in
rational arithmetic from the exact values of the floats:
1. g is a sum of triangles, so it is piecewise linear with knots at multiples of 1/m, and the minimum over [0, 1] is at
   one of the knots k/m, k = 0..m, where g(k/m) = (1/m) sum_i a_i a_{i+k};
2. with no structural assumption: g(t) from the exact overlap length of every pair of steps, at the minimising knot and
   at points between knots.
Both must agree, and both use only the Python standard library.
"""

from __future__ import annotations

import json
import sys
from fractions import Fraction


def knot_bound(a: list[Fraction], m: int) -> tuple[Fraction, int]:
    n, s = len(a), sum(a)
    best = None
    for k in range(m + 1):
        c = sum(a[i] * a[i + k] for i in range(n - k))
        r = c * m / (s * s)                        # g(k/m) / ||f||^2 = (c/m) / (s/m)^2
        if best is None or r < best[0]:
            best = (r, k)
    return best


def g_direct(a: list[Fraction], m: int, t: Fraction) -> Fraction:
    h, total = Fraction(1, m), Fraction(0)
    for i, ai in enumerate(a):
        if not ai:
            continue
        for j, aj in enumerate(a):
            lo, hi = max(i * h, j * h - t), min((i + 1) * h, (j + 1) * h - t)
            if hi > lo:
                total += ai * aj * (hi - lo)
    return total


def decimal_down(r: Fraction, digits: int) -> str:
    """The largest decimal with `digits` places that is <= r (a lower bound must never be rounded up)."""
    q = (r.numerator * 10**digits) // r.denominator
    return f"{q // 10**digits}.{q % 10**digits:0{digits}d}"


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    d = json.loads(open(sys.argv[1]).read())
    m = int(d["steps_per_unit"])
    a = [Fraction(x) for x in d["heights"]]
    if not a or any(x < 0 for x in a) or sum(a) == 0:
        sys.exit("heights must be non-negative and not all zero")
    r, k = knot_bound(a, m)
    s2 = (sum(a) / m) ** 2
    checks = [Fraction(k, m)] + [Fraction(k, m) + Fraction(q, 4 * m) for q in (1, 2, 3) if k < m]
    direct = [g_direct(a, m, t) / s2 for t in checks]
    assert direct[0] == r, "the two exact computations disagree"
    assert all(v >= r for v in direct), "a point between knots is lower: g is not piecewise linear here"
    print(f"n = {len(a)} steps of width 1/{m} (support length {len(a) / m:g})")
    # a lower bound is rounded DOWN, so the printed decimal still follows from the construction
    print(f"C_6.6 >= {decimal_down(r, 12)}   (minimum at t = {k}/{m})")
    print(f"exactly {r.numerator} / {r.denominator}" if len(str(r.denominator)) < 60 else
          f"exactly a rational with a {len(str(r.denominator))}-digit denominator")
    print("direct overlap integration agrees at the knot and is higher between knots:",
          ", ".join(f"{float(v):.9f}" for v in direct))


if __name__ == "__main__":
    main()
