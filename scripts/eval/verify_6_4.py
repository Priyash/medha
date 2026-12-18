"""Verify upper bounds for problem 6.4 (autocorrelation inequalities for signed f) from a construction file, exactly.

    python scripts/eval/verify_6_4.py data/constructions/6.4a_medha_lbfgs_n1600_int.json

Problem 6.4 (Georgiev, Gomez-Serrano, Tao, Wagner 2025): for every f: [-1/4, 1/4] -> R,
    (a) max_t |f*f(t)| >= C_6.4 (int f)^2,        (b) |max_t f*f(t)| >= C'_6.4 (int f)^2.
The file holds n heights (any sign, non-zero sum) of a step function on n equal intervals of (-1/4, 1/4): a JSON list, or
a dict with "heights", or [{"name": ..., "list": [...]}]. f*f is piecewise linear with knot values c_k / (2n), c = a (*) a,
and 0 at t = +-1/2, so both maxima sit at knots and exactly
    C_6.4 <= R_a = 2n max|c_k| / (sum a)^2,       C'_6.4 <= R_b = 2n max c_k / (sum a)^2.
Exact integer arithmetic throughout (floats are converted to their exact dyadic rationals): the autoconvolution by
Kronecker substitution (q = p - m, c = p*p - 2 p*m + m*m with p, m >= 0), checked against the direct sum at every lag
(n is at most a few thousand) or at the maximising and sampled lags. Standard library only. The printed decimals are
rounded UP (an upper bound must never be rounded down).
"""

from __future__ import annotations

import json
import random
import sys
from fractions import Fraction


def load(path):
    d = json.loads(open(path).read())
    if isinstance(d, dict):
        d = d.get("heights", d.get("sequence", d.get("construction")))
    if isinstance(d, list) and d and isinstance(d[0], dict):
        d = d[0]["list"]
    return d


def to_ints(heights):
    if all(isinstance(h, int) and not isinstance(h, bool) for h in heights):
        return list(heights)
    fr = [Fraction(float(h)) for h in heights]
    den = max(f.denominator for f in fr)
    return [int(f * den) for f in fr]


def convolve_nonneg(u, v):
    n = len(u)
    top = max(max(u), max(v))
    if top == 0:
        return [0] * (2 * n - 1)
    width = (2 * top.bit_length() + n.bit_length() + 8) // 8 + 1
    pack = lambda q: int.from_bytes(b"".join(x.to_bytes(width, "little") for x in q), "little")   # noqa: E731
    raw = (pack(u) * pack(v)).to_bytes(width * (2 * n), "little")
    return [int.from_bytes(raw[i * width:(i + 1) * width], "little") for i in range(2 * n - 1)]


def direct(q, k):
    n = len(q)
    return sum(q[i] * q[k - i] for i in range(max(0, k - n + 1), min(k, n - 1) + 1))


def exact_bounds(heights):
    q = to_ints(heights)
    s = sum(q)
    if not q or s == 0:
        raise ValueError("heights must be a non-empty list with a non-zero sum")
    p, m = [max(x, 0) for x in q], [max(-x, 0) for x in q]
    c = [x - 2 * y + z for x, y, z in zip(convolve_nonneg(p, p), convolve_nonneg(p, m), convolve_nonneg(m, m))]
    hi, lo = max(c), min(c)
    if len(q) <= 3000:
        lags = range(len(c))
    else:
        rng = random.Random(0)
        lags = sorted({c.index(hi), c.index(lo)} | {rng.randrange(len(c)) for _ in range(50)})
    for k in lags:
        assert c[k] == direct(q, k), f"the two exact convolutions disagree at lag {k}"
    assert sum(c) == s * s
    n = len(q)
    return Fraction(2 * n * max(hi, -lo), s * s), Fraction(2 * n * hi, s * s)


def decimal_up(r: Fraction, digits: int) -> str:
    q = -((-r.numerator * 10**digits) // r.denominator)
    return f"{q // 10**digits}.{q % 10**digits:0{digits}d}"


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    heights = load(sys.argv[1])
    ra, rb = exact_bounds(heights)
    print(f"n = {len(heights)}, negative heights: {sum(1 for h in heights if h < 0)}")
    print(f"(a) C_6.4  <= {decimal_up(ra, 10)}")
    print(f"(b) C'_6.4 <= {decimal_up(rb, 10)}")
    for name, r in (("R_a", ra), ("R_b", rb)):
        print(f"{name} exactly " + (f"{r.numerator} / {r.denominator}" if len(str(r.denominator)) <= 60
                                    else f"a rational with a {len(str(r.denominator))}-digit denominator"))


if __name__ == "__main__":
    main()
