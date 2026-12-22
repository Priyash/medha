#!/usr/bin/env python3
"""Independent exact verifier for upper-bound certificates of Tao et al. problem 6.4(b)
(Einstein Arena "Third Autocorrelation Inequality (Upper Bound)").

Written from the problem definition only; shares no code with any other verifier in the repo.

PROBLEM.  For f: R -> R supported on [-1/4, 1/4] with int f != 0,
    C'_6.4 <= Q(f) := sup_t (f*f)(t) / (int f)^2,   (f*f)(t) = int f(t-x) f(x) dx
(no absolute value inside the sup).

CONSTRUCTION.  Heights a_0..a_{n-1}; h = 1/(2n); I_i = [-1/4 + i h, -1/4 + (i+1) h);
f = sum_i a_i 1_{I_i}.

DERIVATION (proof).
 (1) int f = h * S,  S = sum_i a_i.
 (2) Let T = 1_{[0,h)} * 1_{[0,h)}.  T(t) = |[0,h) cap [t-h,t)| = max(0, h - |t - h|):
     the "tent" of height h, centred at h, supported on [0, 2h], linear on [0,h] and [h,2h].
     Translation commutes with convolution, so 1_{I_i} * 1_{I_j}(t) = T(t - (-1/2 + (i+j) h)),
     a tent centred at u_{i+j}, where u_k := -1/2 + (k+1) h, k = 0..2n-2.
     Hence (f*f)(t) = sum_k c_k * tent_k(t), with c_k := sum_{i+j=k} a_i a_j (the discrete
     autoconvolution) and tent_k(t) = max(0, h - |t - u_k|).
 (3) The knots u_{-1} = -1/2, u_0, ..., u_{2n-2}, u_{2n-1} = 1/2 are spaced exactly h apart.
     tent_k equals h at u_k and 0 at every other knot, and every tent is affine between
     consecutive knots.  So f*f is continuous and piecewise linear with knots u_{-1..2n-1},
     with (f*f)(u_k) = h c_k for 0 <= k <= 2n-2, (f*f)(+-1/2) = 0, and f*f = 0 outside
     [-1/2, 1/2].  An affine function on a closed interval attains its max at an endpoint,
     so sup_t (f*f)(t) = max(0, h * max_k c_k)   (attained; the 0 comes from |t| >= 1/2).
 (4) sum_k c_k = S^2 > 0 (whenever S != 0), and there are 2n-1 terms, so
     max_k c_k >= S^2/(2n-1) > 0.  Therefore the "0" branch never wins, the max is never
     negative, and
         Q(f) = h max_k c_k / (h S)^2 = max_k c_k / (h S^2) = 2n * max_k c_k / S^2,
     which is also >= 2n/(2n-1) > 1.
 (5) Arena discretisation: C(v) = |max_j (conv(v,v)_j dx)| / (sum(v) dx)^2, dx = 0.5/n = h.
     conv(v,v)_j = c_j, so C(v) = h max c / (h^2 S^2) (the abs is a no-op by (4)) = Q(f).
     So the Arena score equals the exact continuous functional for step functions.
 (6) Q is invariant under a_i -> lambda a_i (lambda != 0), so we may scale the exact
     rational heights by their common denominator D to integers A_i = D a_i, and
         Q = 2n * max_k C_k / (sum A)^2,  C = A * A  (integer autoconvolution).

EXACTNESS.  Each JSON number is parsed by float() (correctly rounded to binary64), then
Fraction(float) is the exact dyadic rational of that binary64.  All further arithmetic is
integer.  Three integer convolution methods are implemented:
  - schoolbook O(n^2)
  - Karatsuba on integer lists
  - Kronecker substitution with biased digits (see kronecker_autoconv for the proof)
and cross-checked against each other (schoolbook where n is small enough).

Output: exact Fraction Q, and its decimal rounded UP to 10 places = ceil(Q*10^10)/10^10.
"""
import glob
import json
import math
import os
import sys
import time
from fractions import Fraction

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTDIR = os.path.join(REPO, "results", "verify64b")


# ---------------------------------------------------------------- loading
class Anomaly(Exception):
    pass


def load_heights(path):
    """Return list of Fractions; raise Anomaly on non-finite or non-numeric entries."""
    bad = []

    def pconst(s):  # NaN / Infinity / -Infinity tokens
        bad.append(s)
        return float(s)

    with open(path) as fh:
        d = json.load(fh, parse_float=float, parse_int=int, parse_constant=pconst)
    h = d["heights"]
    if bad:
        raise Anomaly("non-finite tokens in file: %r" % bad[:5])
    out = []
    for i, x in enumerate(h):
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            raise Anomaly("non-numeric height at %d: %r" % (i, x))
        if isinstance(x, float) and not math.isfinite(x):
            raise Anomaly("non-finite height at %d" % i)
        out.append(Fraction(x))  # exact for int and binary64
    return out, d


def to_integers(fr):
    """Scale exact rationals by the common denominator to integers (Q is scale invariant)."""
    D = 1
    for q in fr:
        D = D * q.denominator // math.gcd(D, q.denominator)
    A = [q.numerator * (D // q.denominator) for q in fr]
    return A, D


# ---------------------------------------------------------------- convolutions
def schoolbook_autoconv(A):
    n = len(A)
    C = [0] * (2 * n - 1)
    for i, ai in enumerate(A):
        if ai == 0:
            continue
        for j in range(n):
            C[i + j] += ai * A[j]
    return C


def _school(a, b):
    if not a or not b:
        return []
    C = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                C[i + j] += ai * bj
    return C


def _add(x, y):
    if len(x) < len(y):
        x, y = y, x
    r = list(x)
    for i, v in enumerate(y):
        r[i] += v
    return r


def karatsuba(a, b):
    """Exact product of integer polynomials (coefficient lists).
    With a = a0 + x^m a1, b = b0 + x^m b1:
      ab = z0 + x^m (z1 - z0 - z2) + x^{2m} z2,
      z0 = a0 b0, z2 = a1 b1, z1 = (a0+a1)(b0+b1)  -- an algebraic identity, so exact over Z."""
    if len(a) < 48 or len(b) < 48:
        return _school(a, b)
    m = max(len(a), len(b)) // 2
    a0, a1 = a[:m], a[m:]
    b0, b1 = b[:m], b[m:]
    z0 = karatsuba(a0, b0)
    z2 = karatsuba(a1, b1)
    z1 = karatsuba(_add(a0, a1), _add(b0, b1))
    mid = list(z1)
    for i, v in enumerate(z0):
        mid[i] -= v
    for i, v in enumerate(z2):
        mid[i] -= v
    out = [0] * (len(a) + len(b) - 1)
    for i, v in enumerate(z0):
        out[i] += v
    for i, v in enumerate(mid):
        if i + m < len(out):
            out[i + m] += v
        elif v != 0:
            raise AssertionError("karatsuba overflow")
    for i, v in enumerate(z2):
        out[i + 2 * m] += v
    return out


def kronecker_autoconv(A):
    """Exact autoconvolution via one big-integer square.
    Proof.  Let M = max|A_i|.  Every C_k = sum_{i+j=k} A_i A_j has |C_k| <= n M^2.
    Choose a width b (multiple of 8) with 2^(b-1) > n M^2 and put X = 2^b.
    P := sum_i A_i X^i (signed integer).  P^2 = sum_k C_k X^k (polynomial identity evaluated
    at X).  Add the bias B := sum_{k=0}^{2n-2} 2^(b-1) X^k:
      P^2 + B = sum_k (C_k + 2^(b-1)) X^k,  with each digit C_k + 2^(b-1) in [1, X - 1].
    Base-X representation with digits in [0, X) is unique, so the little-endian b-bit chunks
    of P^2 + B are exactly C_k + 2^(b-1); subtract the bias to recover C_k.  (P^2 + B > 0, so
    to_bytes is valid; P is built as Ppos - Pneg from nonnegative byte strings.)"""
    n = len(A)
    M = max(abs(x) for x in A)
    if M == 0:
        return [0] * (2 * n - 1)
    bound = n * M * M
    b = bound.bit_length() + 1  # 2^(b-1) >= 2^bitlen > bound
    b = (b + 7) // 8 * 8
    w = b // 8
    pos = b"".join((x if x > 0 else 0).to_bytes(w, "little") for x in A)
    neg = b"".join((-x if x < 0 else 0).to_bytes(w, "little") for x in A)
    P = int.from_bytes(pos, "little") - int.from_bytes(neg, "little")
    half = 1 << (b - 1)
    K = 2 * n - 1
    bias = int.from_bytes(half.to_bytes(w, "little") * K, "little")
    R = P * P + bias
    raw = R.to_bytes(w * K, "little")
    if R >> (b * K):
        raise AssertionError("kronecker overflow")
    return [int.from_bytes(raw[k * w:(k + 1) * w], "little") - half for k in range(K)]


# ---------------------------------------------------------------- the bound
def bound_from_conv(C, S, n):
    if S == 0:
        raise Anomaly("sum of heights is zero")
    mc = max(C)
    if mc <= 0:  # impossible by (4); keep as a hard guard
        raise Anomaly("max autoconvolution <= 0")
    if sum(C) != S * S:  # identity sum_k c_k = S^2: independent consistency check
        raise AssertionError("sum(C) != S^2")
    return Fraction(2 * n * mc, S * S), mc


def ceil_dec(q, places=10):
    s = 10 ** places
    num = -((-q.numerator * s) // q.denominator)  # ceil(q * 10^places)
    sign = "-" if num < 0 else ""
    num = abs(num)
    return "%s%d.%0*d" % (sign, num // s, places, num % s)


def float_check(heights):
    try:
        import numpy as np
    except ImportError:
        return None
    v = np.array([float(x) for x in heights])
    n = len(v)
    dx = 0.5 / n
    return float(abs(np.max(np.convolve(v, v) * dx)) / (np.sum(v) * dx) ** 2)


def verify_file(path, school_max=4800):
    t0 = time.time()
    fr, raw = load_heights(path)
    n = len(fr)
    if n == 0:
        raise Anomaly("empty heights")
    A, D = to_integers(fr)
    S = sum(A)
    tk = time.time()
    Ck = kronecker_autoconv(A)
    tk = time.time() - tk
    ta = time.time()
    Ca = karatsuba(A, A)
    ta = time.time() - ta
    methods = {"kronecker": tk, "karatsuba": ta}
    if Ck != Ca:
        raise AssertionError("kronecker != karatsuba for %s" % path)
    if n <= school_max:
        ts = time.time()
        Cs = schoolbook_autoconv(A)
        methods["schoolbook"] = time.time() - ts
        if Cs != Ck:
            raise AssertionError("schoolbook != kronecker for %s" % path)
    Q, mc = bound_from_conv(Ck, S, n)
    argmax = [k for k, c in enumerate(Ck) if c == mc]
    # near-ties (relative gap < 1e-12) are informative only
    near = sum(1 for c in Ck if c != mc and (mc - c) * 10 ** 12 < mc)
    return {
        "file": os.path.relpath(path, REPO),
        "n": n,
        "n_field": raw.get("n"),
        "denominator_bits": D.bit_length() - 1,
        "max_int_bits": max(abs(a) for a in A).bit_length(),
        "sum_heights_sign": 1 if S > 0 else -1,
        "num_negative_heights": sum(1 for a in A if a < 0),
        "num_zero_heights": sum(1 for a in A if a == 0),
        "exact_num": str(Q.numerator),
        "exact_den": str(Q.denominator),
        "ceil10": ceil_dec(Q),
        "argmax_k": argmax,
        "argmax_t": [str(Fraction(-1, 2) + Fraction(k + 1, 2 * n)) for k in argmax],
        "near_ties_rel1e-12": near,
        "float_arena_score": float_check(raw["heights"]),
        "methods_seconds": methods,
        "seconds": time.time() - t0,
        "_Q": Q,
    }


def self_test():
    """Cross-check the three convolution methods on random signed integer inputs, and the
    formula against a brute-force exact evaluation of f*f on a fine grid of t."""
    import random
    rng = random.Random(12345)
    for trial in range(60):
        n = rng.choice([1, 2, 3, 7, 47, 48, 49, 100, 257, 600])
        bits = rng.choice([1, 8, 60, 200])
        A = [rng.randint(-(1 << bits), 1 << bits) for _ in range(n)]
        c1 = schoolbook_autoconv(A)
        assert c1 == karatsuba(A, A), ("kara", n)
        assert c1 == kronecker_autoconv(A), ("kron", n)
    # brute-force check of (3): evaluate (f*f)(t) exactly at rational t by direct overlap
    # integration, compare sup over a grid containing all knots with the formula.
    for trial in range(20):
        n = rng.randint(1, 9)
        a = [Fraction(rng.randint(-5, 9), rng.randint(1, 4)) for _ in range(n)]
        if sum(a) == 0:
            continue
        h = Fraction(1, 2 * n)
        L = [Fraction(-1, 4) + i * h for i in range(n)]

        def ff(t):  # int f(t-x) f(x) dx = sum_{i,j} a_i a_j |{x in I_j : t - x in I_i}|
            tot = Fraction(0)
            for i in range(n):
                for j in range(n):
                    lo = max(L[j], t - L[i] - h)
                    hi = min(L[j] + h, t - L[i])
                    if hi > lo:
                        tot += a[i] * a[j] * (hi - lo)
            return tot

        grid = [Fraction(-3, 4) + Fraction(k, 8 * n) for k in range(12 * n + 1)]
        sup = max(ff(t) for t in grid)
        Q = sup / (h * sum(a)) ** 2
        A, _ = to_integers(a)
        Qf, _ = bound_from_conv(schoolbook_autoconv(A), sum(A), n)
        assert Q == Qf, (a, Q, Qf)
    return True


def main(argv):
    t_all = time.time()
    self_test()
    print("self-test passed (3 convolution methods agree; formula == brute force sup)")
    files = sorted(glob.glob(os.path.join(REPO, "data/constructions/6.4b_medha_basin_*.json")))
    files += sorted(glob.glob(os.path.join(REPO, "results/basins64b2/RECORD_*.json")))
    if argv:
        files = argv
    rows = []
    # pass 1: compute, without looking at stored certified fields
    for p in files:
        try:
            r = verify_file(p)
        except Anomaly as e:
            r = {"file": os.path.relpath(p, REPO), "anomaly": str(e)}
        rows.append(r)
        print("%-62s n=%-5s %s  (%.1fs)" % (r["file"], r.get("n"), r.get("ceil10", r.get("anomaly")),
                                           r.get("seconds", 0)), flush=True)
    # pass 2: compare with stored fields
    for p, r in zip(files, rows):
        if "_Q" not in r:
            continue
        with open(p) as fh:
            d = json.load(fh)
        Q = r.pop("_Q")
        cmp = {}
        se = d.get("certified_exact_b")
        if se is not None:
            cmp["stored_exact_b"] = se if isinstance(se, (str, int)) else repr(se)
            try:
                if isinstance(se, dict):
                    sq = Fraction(int(se["num"]), int(se["den"]))
                elif isinstance(se, list):
                    sq = Fraction(int(se[0]), int(se[1]))
                else:
                    sq = Fraction(str(se))
                cmp["exact_match"] = (sq == Q)
            except Exception as e:  # unknown format
                cmp["exact_match"] = "unparsed: %s" % e
        su = d.get("certified_upper_bound_b")
        if su is not None:
            cmp["stored_upper_bound_b"] = su
            try:
                sf = Fraction(str(su))
                cmp["stored_ub_ge_exact"] = sf >= Q
                cmp["ceil10_match"] = (Fraction(r["ceil10"]) == sf)
            except Exception as e:
                cmp["ceil10_match"] = "unparsed: %s" % e
        if r.get("n_field") is not None and r["n_field"] != r["n"]:
            cmp["n_field_mismatch"] = True
        r["compare"] = cmp
    os.makedirs(OUTDIR, exist_ok=True)
    for r in rows:
        r.pop("_Q", None)
    with open(os.path.join(OUTDIR, "results.json"), "w") as fh:
        json.dump(rows, fh, indent=1)
    print()
    print("%-58s %5s %14s %16s %s" % ("file", "n", "ours(ceil10)", "stored_ub_b", "exact_match/ceil_match"))
    for r in rows:
        c = r.get("compare", {})
        print("%-58s %5s %14s %16s %s/%s" % (r["file"].replace("data/constructions/", "").replace(
            "results/basins64b2/", "R/"), r.get("n"), r.get("ceil10", r.get("anomaly")),
            c.get("stored_upper_bound_b"), c.get("exact_match"), c.get("ceil10_match")))
    print("total %.1fs" % (time.time() - t_all))


if __name__ == "__main__":
    main(sys.argv[1:])
