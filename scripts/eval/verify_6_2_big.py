"""Exact certificate for problem 6.2 with large integer heights (e.g. 262,144 heights up to 1e12), standard library only.

    python scripts/eval/verify_6_2_big.py heights.json

Kronecker substitution: pack the heights as base-2^b digits of one integer A with b large enough that no autoconvolution
value reaches 2^b; then the digits of A*A are exactly the autoconvolution values. C <= 2 n max_k c_k / S^2, printed exactly
and rounded UP (an upper bound must never be rounded down). Heights may be floats only if they are integers.
"""
import json, sys
from fractions import Fraction

def main(path):
    d = json.load(open(path)); h = d["heights"] if isinstance(d, dict) else d
    a = [int(x) for x in h]
    assert all(x == y for x, y in zip(a, h)) and min(a) >= 0, "heights must be non-negative integers"
    n, S, mx = len(a), sum(a), max(a)
    b = (n * mx * mx).bit_length() + 2
    nbytes = (b + 7) // 8
    A = int.from_bytes(b"".join(x.to_bytes(nbytes, "little") for x in a), "little")
    sq = (A * A).to_bytes(nbytes * (2 * n), "little")
    M = max(int.from_bytes(sq[k * nbytes:(k + 1) * nbytes], "little") for k in range(2 * n - 1))
    r = Fraction(2 * n * M, S * S)
    q = -((-r.numerator * 10**10) // r.denominator)
    print(f"n = {n}, S = {S}, M = {M}")
    print(f"C_6.2 <= {q // 10**10}.{q % 10**10:010d}   (rounded up; exact {float(r):.15f})")

if __name__ == "__main__":
    main(sys.argv[1])
