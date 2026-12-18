"""Verify an upper bound for problem 6.5 (Erdős's minimum overlap problem) from a construction file, exactly.

    python scripts/eval/verify_6_5.py data/constructions/6.5_medha_<...>.json

The file holds n non-negative heights p_0..p_{n-1} (a JSON list, or a dict with "heights" or "sequence"): a step
function on n equal intervals of [-1, 1] up to scale, f = p * n / (2 * sum p), so int f = 1. It is admissible iff
n * max(p) <= 2 * sum(p) (f <= 1). With g = 1 - f on [-1, 1] and zero outside, x -> int f(t) g(x+t) dt is piecewise
linear with knots at multiples of the step 2/n, so its sup is a knot value and, with q_j = 2 s - n p_j (s = sum p),

    C_6.5 <= M = max_k sum_i p_i q_{i+k} / (2 s^2)        (0 <= i, i+k < n; k = -(n-1)..n-1).

Integer heights are used as they are; floats are converted to their exact dyadic rationals first. Everything is
Python integer arithmetic: no floating point, standard library only. Prints the bound rounded UP.
"""

from __future__ import annotations

import json
import math
import sys
from fractions import Fraction


def integer_heights(p) -> list[int]:
    if all(isinstance(x, int) and not isinstance(x, bool) for x in p):
        return list(p)
    fr = [Fraction(x) for x in p]                      # exact for floats (dyadic) and ints
    den = 1
    for f in fr:
        den = den * f.denominator // math.gcd(den, f.denominator)
    return [int(f * den) for f in fr]


def exact_bound(p) -> Fraction:
    a = integer_heights(p)
    n = len(a)
    s = sum(a)
    if n < 2 or min(a) < 0 or s <= 0:
        raise ValueError("need n >= 2 non-negative heights with a positive sum")
    if n * max(a) > 2 * s:
        raise ValueError("not admissible: a normalised height exceeds 1 (n * max(p) > 2 * sum(p))")
    q = [2 * s - n * x for x in a]
    best = max(sum(a[i] * q[i + k] for i in range(max(0, -k), min(n, n - k))) for k in range(-(n - 1), n))
    return Fraction(best, 2 * s * s)


def decimal_up(r: Fraction, digits: int) -> str:
    """The smallest decimal with `digits` places that is >= r (an upper bound must never be rounded down)."""
    q = -((-r.numerator * 10**digits) // r.denominator)
    return f"{q // 10**digits}.{q % 10**digits:0{digits}d}"


def load(path):
    d = json.loads(open(path).read())
    if isinstance(d, dict):
        d = d.get("heights", d.get("sequence"))
    if not isinstance(d, list):
        raise ValueError("expected a list of heights, or a dict with 'heights' or 'sequence'")
    return d


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    p = load(sys.argv[1])
    r = exact_bound(p)
    print(f"n = {len(p)}")
    print(f"C_6.5 <= {decimal_up(r, 12)}")
    print(f"exactly {r.numerator} / {r.denominator}")


if __name__ == "__main__":
    main()
