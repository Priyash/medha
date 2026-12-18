"""Verify a lower bound for problem 6.3 (the second autocorrelation inequality) from a construction file, exactly.

    python scripts/eval/verify_6_3.py data/constructions/6.3_medha_lbfgs_n126980_int.json

C_6.3 is the best constant with ||f*f||_2^2 <= C ||f*f||_1 ||f*f||_inf for non-negative f (Georgiev, Gomez-Serrano, Tao,
Wagner 2025, Problem 6.3). The file holds n non-negative heights of a step function on n equal intervals: a JSON list, or
a dict with "heights" (or "sequence"), or ThetaEvolve's [{"name": ..., "list": [...]}]. With c = a (*) a, f*f is
piecewise linear with knot values proportional to 0, c_0, ..., c_{2n-2}, 0, which gives exactly

    C_6.3 >= Q = (2 sum c_k^2 + sum c_k c_{k+1}) / (3 sum c_k max c_k).

Two exact computations of c, both in integers (floats are first converted to their exact dyadic rationals):
1. Kronecker substitution: pack the integers into one big integer, square it, unpack the digits (standard library only);
2. an independent check at sampled lags k: c_k = sum_i q_i q_{k-i} directly, including every lag attaining the maximum.
The printed decimal is rounded DOWN (a lower bound must never be rounded up).
"""

from __future__ import annotations

import json
import random
import sys
from fractions import Fraction


def load(path):
    d = json.loads(open(path).read())
    if isinstance(d, dict):
        d = d.get("heights", d.get("sequence"))
    if isinstance(d, list) and d and isinstance(d[0], dict):
        d = d[0]["list"]
    return d


def to_ints(heights):
    if all(isinstance(h, int) and not isinstance(h, bool) for h in heights):
        return list(heights)
    fr = [Fraction(float(h)) for h in heights]
    den = max(f.denominator for f in fr)                     # a power of two: every denominator divides it
    return [int(f * den) for f in fr]


def autoconvolution(q):
    n = len(q)
    width = (2 * max(q).bit_length() + n.bit_length() + 8) // 8 + 1
    x = int.from_bytes(b"".join(v.to_bytes(width, "little") for v in q), "little")
    raw = (x * x).to_bytes(width * (2 * n), "little")
    return [int.from_bytes(raw[i * width:(i + 1) * width], "little") for i in range(2 * n - 1)]


def direct(q, k):
    n = len(q)
    return sum(q[i] * q[k - i] for i in range(max(0, k - n + 1), min(k, n - 1) + 1))


def exact_bound(heights) -> Fraction:
    q = to_ints(heights)
    if not q or any(v < 0 for v in q) or not any(q):
        raise ValueError("heights must be a non-empty list of non-negative numbers, not all zero")
    c = autoconvolution(q)
    top = max(c)
    rng = random.Random(0)
    lags = {k for k, v in enumerate(c) if v == top} | {rng.randrange(len(c)) for _ in range(20)} | {0, len(c) - 1}
    for k in sorted(lags)[:60]:
        assert c[k] == direct(q, k), f"the two exact convolutions disagree at lag {k}"
    assert sum(c) == sum(q) ** 2, "sum of the autoconvolution != (sum of heights)^2"
    num = 2 * sum(v * v for v in c) + sum(c[k] * c[k + 1] for k in range(len(c) - 1))
    return Fraction(num, 3 * sum(c) * top)


def decimal_down(r: Fraction, digits: int) -> str:
    q = (r.numerator * 10**digits) // r.denominator
    return f"{q // 10**digits}.{q % 10**digits:0{digits}d}"


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    heights = load(sys.argv[1])
    r = exact_bound(heights)
    print(f"n = {len(heights)}")
    print(f"C_6.3 >= {decimal_down(r, 10)}")
    print(f"exactly a rational with a {len(str(r.denominator))}-digit denominator" if len(str(r.denominator)) > 60
          else f"exactly {r.numerator} / {r.denominator}")


if __name__ == "__main__":
    main()
