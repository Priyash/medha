"""Independent referee check for Problem 6.6 (lower bound on C_6.6).

f = sum_i a_i 1[i/m, (i+1)/m).  g(t) = int f(x) f(x+t) dx.
For a step function on a uniform grid of width h = 1/m, g is continuous and piecewise
linear in t with knots at t = k h (it is a sum of shifted triangle functions
a_i a_j * h * Lambda((t - (j-i) h)/h)).  Hence min_{0<=t<=1} g is attained at a knot
k = 0..m (t = 1 is itself the knot k = m), with g(k h) = h * c_k, c_k = sum_i a_i a_{i+k}.
||f||_1 = h * sum |a_i|.  Bound: C >= min_k g(kh) / ||f||_1^2 = m * min_k c_k / (sum|a_i|)^2.
"""
import json, sys, math, random
from fractions import Fraction
import numpy as np


def exact_bound(a, m):
    fa = [Fraction(x) for x in a]  # exact binary value of each float
    N = len(fa)
    c = []
    for k in range(m + 1):
        s = Fraction(0)
        for i in range(N - k):
            if fa[i] and fa[i + k]:
                s += fa[i] * fa[i + k]
        c.append(s)
    L1 = sum(abs(x) for x in fa)
    vals = [m * ck / (L1 * L1) for ck in c]
    kmin = min(range(m + 1), key=lambda k: vals[k])
    return vals[kmin], kmin, vals


def g_direct(af, h, t):
    """int f(x) f(x+t) dx by exact integration of the piecewise-constant integrand on merged
    breakpoints -- no assumption about the shape of g."""
    N = len(af)
    bp1 = h * np.arange(N + 1)
    bp = np.unique(np.concatenate([bp1, bp1 - t]))
    bp = bp[(bp >= 0) & (bp <= N * h)]
    mids = 0.5 * (bp[:-1] + bp[1:])
    w = np.diff(bp)

    def f(x):
        j = np.floor(x / h).astype(np.int64)
        ok = (j >= 0) & (j < N)
        out = np.zeros_like(x)
        out[ok] = af[j[ok]]
        return out

    return float(np.sum(w * f(mids) * f(mids + t)))


def numerical(af, m, label, sub=40):
    h = 1.0 / m
    L1 = h * np.abs(af).sum()
    # (a) direct exact-integrand integration on a fine t grid, 'sub' points per knot interval,
    # offset so most points lie strictly between knots, plus random t.
    ts = np.concatenate([np.linspace(0, 1, m * sub + 1), np.random.uniform(0, 1, 400)])
    g = np.array([g_direct(af, h, t) for t in ts])
    j = int(np.argmin(g))
    print(f"  [{label}] direct integration on {len(ts)} t in [0,1]: min g/||f||^2 = {g[j] / L1**2:.12f} at t = {ts[j]:.6f}")
    # (b) plain Riemann (midpoint) sum on a fine x grid, shifts on that grid
    r = 16
    fine = np.repeat(af, r)
    dx = h / r
    M = len(fine)
    Lp = 1 << int(np.ceil(np.log2(2 * M)))
    F = np.fft.rfft(fine, Lp)
    corr = np.fft.irfft(F * np.conj(F), Lp)[: m * r + 1] * dx  # g at t = s*dx, s=0..m r
    s = int(np.argmin(corr))
    print(f"  [{label}] fine-grid correlation (dx = h/{r}): min = {corr[s] / L1**2:.12f} at t = {s * dx:.6f}")
    return g[j] / L1 ** 2


def main(path):
    d = json.load(open(path))
    m = d["steps_per_unit"]
    a = d["heights"]
    print(f"m = {m}, N = {len(a)} cells -> support [0, {len(a)}/{m}] = length {len(a) / m}")
    assert all(isinstance(x, (int, float)) and math.isfinite(x) for x in a)
    print(f"  min height {min(a)!r}, max {max(a)!r}, negatives {sum(1 for x in a if x < 0)}")
    print(f"  first/last nonzero index: {next(i for i, x in enumerate(a) if x)}, {max(i for i, x in enumerate(a) if x)}")
    val, k, vals = exact_bound(a, m)
    print(f"  exact bound = {val.numerator} / {val.denominator}")
    print(f"             ~ {float(val):.12f} at t = {k}/{m}")
    srt = sorted(range(m + 1), key=lambda i: vals[i])[:5]
    print("  five smallest knots:", [(i, f"{float(vals[i]):.12f}") for i in srt])
    numerical(np.array(a, dtype=float), m, "claim")


if __name__ == "__main__":
    np.random.seed(2)
    main(sys.argv[1])
