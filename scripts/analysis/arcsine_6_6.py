"""Problem 6.6: what the arcsine density gives under the problem as the AlphaEvolve paper states it (the 0.37 discrepancy).

    python scripts/analysis/arcsine_6_6.py

f(x) = 1/sqrt(1 - 4x^2) on [-1/2, 1/2], ||f||_1 = pi/2. Prints r(s) = g(s)/||f||_1^2, where g is the autocorrelation,
and the best bound over stretched supports L in [1, 2]: min over s in [0, 1/L] of r(s)/L. The singularities are removed
by x = sin(phi)/2, then phi = phi_max - w^2, and the smooth integrand is integrated by Gauss-Legendre. Result
(16 Dec 2026): r decreases to 1/pi, and the best stretch gives 0.3186, never the 0.37 the paper quotes.
"""

import numpy as np

XG, WG = np.polynomial.legendre.leggauss(4000)


def g(s: float) -> float:
    if s >= 1:
        return 0.0
    phi_max = np.arcsin(1 - 2 * s)
    W = np.sqrt(phi_max + np.pi / 2)
    w, ww = (XG + 1) / 2 * W, WG * W / 2
    y = np.sin(phi_max - w ** 2) / 2 + s
    return float(np.sum(0.5 / np.sqrt(np.maximum(1 - 4 * y * y, 1e-300)) * 2 * w * ww))


def main():
    norm2 = (np.pi / 2) ** 2
    for s in (0.1, 0.3, 0.5, 0.7, 0.9, 0.99):
        print(f"r({s}) = {g(s) / norm2:.6f}")
    ss = np.linspace(0.0005, 0.9999, 2000)
    r = np.array([g(s) for s in ss]) / norm2
    best = max((r[ss <= 1 / L].min() / L, L) for L in np.linspace(1.0, 2.0, 2001))
    print(f"1/pi = {1 / np.pi:.6f}; best stretch L = {best[1]:.4f} gives {best[0]:.6f}")


if __name__ == "__main__":
    main()
