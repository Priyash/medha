"""Independent referee check for Problem 6.2 (upper bound on C_6.2).

f = sum_j a_j 1[x_j, x_j + h),  x_j = -1/4 + j h,  h = 1/(2n), on [-1/4, 1/4].
f*f is piecewise linear in t with knots at t = -1/2 + k h (k = 0..2n);
(f*f)(-1/2 + (k+1) h) = h * b_k with b_k = sum_{i+j=k} a_i a_j, and zero at t = +-1/2.
Ratio = max_t f*f / (int f)^2 = h max b / (h S)^2 = 2n max_k b_k / S^2.
"""
import json, sys, math, random
from fractions import Fraction
import numpy as np


def exact_autoconv_kronecker(a):
    """b_k exactly via Kronecker substitution on Python big ints."""
    if any(x < 0 for x in a):
        raise ValueError("negative")
    maxb = max(a) ** 2 * len(a)
    B = maxb.bit_length() + 2
    # pack
    P = 0
    for x in reversed(a):
        P = (P << B) | x
    Q = P * P
    mask = (1 << B) - 1
    out = []
    for _ in range(2 * len(a) - 1):
        out.append(Q & mask)
        Q >>= B
    assert Q == 0
    return out


def exact_autoconv_split(a):
    """b_k exactly via numpy int64 on 13-bit limbs (cross-check)."""
    a = np.array(a, dtype=np.int64)
    assert a.max() < 2 ** 27
    lo = a & ((1 << 14) - 1)
    hi = a >> 14
    ll = np.convolve(lo, lo)
    lh = np.convolve(lo, hi)
    hh = np.convolve(hi, hi)
    # each convolution term < 2^28 * n < 2^44: no int64 overflow
    return [int(x) + (int(y) << 15) + (int(z) << 28) for x, y, z in zip(ll, lh, hh)]


def direct_conv_at(a_f, h, t):
    """(f*f)(t) = int f(x) f(t-x) dx by exact integration of the piecewise-constant
    integrand over merged breakpoints (no assumption on the shape of f*f)."""
    n = len(a_f)
    lo_edge, hi_edge = -0.25, 0.25
    # breakpoints of f(x): -1/4 + j h ; of f(t-x): t - (-1/4 + j h)
    bp1 = lo_edge + h * np.arange(n + 1)
    bp2 = t - bp1
    bp = np.concatenate([bp1, bp2])
    bp = bp[(bp >= lo_edge) & (bp <= hi_edge)]
    bp = np.unique(np.concatenate([bp, [lo_edge, hi_edge]]))
    mids = 0.5 * (bp[:-1] + bp[1:])
    w = np.diff(bp)

    def f(x):
        j = np.floor((x - lo_edge) / h).astype(np.int64)
        ok = (j >= 0) & (j < n) & (x >= lo_edge) & (x < hi_edge)
        out = np.zeros_like(x)
        out[ok] = a_f[j[ok]]
        return out

    return float(np.sum(w * f(mids) * f(t - mids)))


def main(path, label):
    a = json.load(open(path))
    n = len(a)
    print(f"[{label}] n = {n}")
    is_int = all(isinstance(x, int) for x in a)
    fa = [Fraction(x) if is_int else Fraction(x) for x in a]  # Fraction(float) is exact
    assert all(x >= 0 for x in fa), "negative heights"
    assert all(math.isfinite(float(x)) for x in fa)
    print(f"  integer heights: {is_int}; min {min(a)}, max {max(a)}; zeros {sum(1 for x in a if x == 0)}")
    if is_int:
        b = exact_autoconv_kronecker(a)
        b2 = exact_autoconv_split(a)
        assert b == b2, "exact methods disagree"
        print("  Kronecker and limb-split exact autoconvolutions agree")
        S = sum(a)
        bmax = max(b)
        k = b.index(bmax)
        ratio = Fraction(2 * n * bmax, S * S)
    else:
        # exact rational from the floats, O(n^2) fine for n=208
        b = [sum((fa[i] * fa[kk - i] for i in range(max(0, kk - n + 1), min(kk, n - 1) + 1)), Fraction(0))
             for kk in range(2 * n - 1)]
        S = sum(fa)
        bmax = max(b)
        k = b.index(bmax)
        ratio = 2 * n * bmax / (S * S)
    print(f"  exact ratio = {ratio.numerator} / {ratio.denominator}")
    print(f"  = {ratio.numerator * 10**15 // ratio.denominator / 10**15!r} (truncated), argmax knot k={k}, t = -1/2 + {k+1}/(2n) = {-0.5 + (k+1)/(2*n):.9f}")

    # numerical, no structural assumption: direct integration on a t-grid incl. between knots
    af = np.array([float(x) for x in a], dtype=float)
    Sf = float(af.sum())
    scale = af.max()
    af /= scale  # keep magnitudes moderate
    Sf /= scale
    h = 1.0 / (2 * n)
    # (a) FFT on a refined grid with r sub-cells: f is again a step function on width h/r,
    # gives f*f at all refined knots (includes r-1 points between each pair of coarse knots)
    r = 5 if n > 10000 else 50
    fine = np.repeat(af, r)
    L = 1 << int(np.ceil(np.log2(2 * len(fine))))
    F = np.fft.rfft(fine, L)
    conv = np.fft.irfft(F * F, L)[: 2 * len(fine) - 1] * (h / r)
    num_fft = conv.max() / (h * Sf) ** 2
    print(f"  numerical (FFT, {r} sub-cells, t-grid step h/{r}): max f*f / S^2 = {num_fft:.12f}")
    # (b) direct integration at t near the argmax and at random t
    tk = -0.5 + (k + 1) * h
    ts = list(tk + h * np.linspace(-3, 3, 61)) + [random.uniform(-0.5, 0.5) for _ in range(200)]
    vals = [direct_conv_at(af, h, t) for t in ts]
    best = max(vals)
    print(f"  numerical (direct x-integration at {len(ts)} t incl. off-knot, near argmax): max = {best / (h * Sf)**2:.12f} at t = {ts[vals.index(best)]:.9f}")
    print(f"  float of exact ratio = {float(ratio):.12f}")
    return ratio


if __name__ == "__main__":
    random.seed(1)
    main(sys.argv[1], sys.argv[2])
