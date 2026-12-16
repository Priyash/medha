"""Verify an upper bound for problem 6.2 (the first autocorrelation inequality) from a construction file, exactly.

    python scripts/eval/verify_6_2.py data/constructions/6.2_record_n21104_int.json

The file is a JSON list of n non-negative heights of a step function on n equal intervals of (-1/4, 1/4). The bound is
C_6.2 <= R = 2n * max_k (a*a)_k / (sum a)^2, because f*f is piecewise linear with its maximum at a knot.

- Integer heights: R is computed exactly as a fraction (Python integers, no floating point at all).
- Float heights: each float is converted to its exact dyadic rational first (Fraction(float)), so the result is still
  exact. This is O(n^2) in Python, so it is slow above a few thousand heights.

This script needs only the Python standard library; numpy is used only for speed when available.
"""

from __future__ import annotations

import json
import sys
from fractions import Fraction


def exact_bound(heights) -> Fraction:
    if not heights or any(h < 0 for h in heights):
        raise ValueError("heights must be a non-empty list of non-negative numbers")
    if all(isinstance(h, int) for h in heights):
        ints, scale = list(heights), 1
    else:
        fr = [Fraction(float(h)) for h in heights]
        scale = max(f.denominator for f in fr)                   # a power of two: every denominator divides it
        ints = [int(f * scale) for f in fr]
    n = len(ints)
    try:
        import numpy as np

        # every convolution entry is at most max(q) * sum(q), so int64 is exact when that stays below 2^63
        q = np.array(ints, dtype=np.int64 if max(ints) * sum(ints) < 2**63 else object)
        top = int(np.convolve(q, q).max())
    except ImportError:
        top = max(sum(ints[i] * ints[k - i] for i in range(max(0, k - n + 1), min(k, n - 1) + 1)) for k in range(2 * n - 1))
    return Fraction(2 * n * top, sum(ints) ** 2)


def decimal_up(r: Fraction, digits: int) -> str:
    """The smallest decimal with `digits` places that is >= r (an upper bound must never be rounded down)."""
    q = -((-r.numerator * 10**digits) // r.denominator)
    return f"{q // 10**digits}.{q % 10**digits:0{digits}d}"


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    heights = json.loads(open(sys.argv[1]).read())
    r = exact_bound(heights)
    print(f"n = {len(heights)}")
    # an upper bound is rounded UP, so the printed decimal still follows from the construction
    print(f"C_6.2 <= {decimal_up(r, 10)}")
    print(f"exactly {r.numerator} / {r.denominator}")


if __name__ == "__main__":
    main()
