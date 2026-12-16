"""Control for 6.6: Barnard-Steinerberger construction, discretised by exact cell averages.
f(x) = chi[-L,L](x) / sqrt(1 - x^2/L^2) - (1/4) chi[-1/4,1/4](x) / sqrt(1 - 4 x^2),  L = 1/2 + eps.
Grid: cells of width 1/m starting at -L, eps = q/m so -L and -1/4 are grid points (4 | m).
"""
import sys, math
import numpy as np
sys.path.insert(0, "/tmp/indep/ref")
from p66 import exact_bound, numerical


def bs_heights(m, q=1, middle=True):
    L = 0.5 + q / m
    N = m + 2 * q
    edges = [-L + i / m for i in range(N + 1)]
    edges[-1] = L
    a = []
    for i in range(N):
        u, v = edges[i], edges[i + 1]
        I = L * (math.asin(max(-1.0, min(1.0, v / L))) - math.asin(max(-1.0, min(1.0, u / L))))
        if middle and u >= -0.25 - 1e-12 and v <= 0.25 + 1e-12:
            I -= 0.125 * (math.asin(2 * v) - math.asin(2 * u))
        a.append(I * m)
    return a


def run(m, q, middle, do_exact):
    a = bs_heights(m, q, middle)
    af = np.array(a)
    h = 1 / m
    L1 = h * np.abs(af).sum()
    print(f"m={m} eps={q}/{m} middle-bump-removed={middle}: N={len(a)}, min height {min(a):.4f}, ||f||_1 = {L1:.6f}")
    if do_exact:
        val, k, _ = exact_bound(a, m)
        print(f"  exact (rational from float heights): {float(val):.12f} at t = {k}/{m}")
    c = np.correlate(af, af, mode="full")[len(af) - 1:][: m + 1] * h
    k = int(np.argmin(c))
    print(f"  float knots: {c[k] / L1**2:.12f} at t = {k}/{m}")


if __name__ == "__main__":
    np.random.seed(3)
    run(400, 1, False, True)
    run(400, 1, True, True)
    a = np.array(bs_heights(400, 1, True))
    numerical(a, 400, "BS m=400")
    for m, q in [(1000, 1), (4000, 1), (4000, 4), (20000, 1), (20000, 20)]:
        run(m, q, True, False)
