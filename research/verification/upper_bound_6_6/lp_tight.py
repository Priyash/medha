"""Negative result, part 1: the LP relaxation used by Barnard-Steinerberger is tight.

Relaxation (P): g in L1(R) even, g >= 0, g >= m on [-1,1], g-hat >= 0, int g = 1.
Claim: sup m over (P) equals 1/(2(1+lambda)) = 0.4107674...
Upper bound = the paper's argument. Lower bound: explicit feasible g below.

g = T + c * Lap_eps,
  T = chi_[-(1+eta),1+eta] * (1/(2 eta)) chi_[-eta,eta]   (trapezoid, == 1 on [-1,1], >= 0)
  Lap_eps(t) = exp(-|t|/eps)/(2 eps)                       (>= 0, FT = 1/(1+(2 pi eps xi)^2) > 0)
g-hat(xi) = 2(1+eta) sinc(2pi(1+eta)xi) sinc(2 pi eta xi) + c/(1+(2 pi eps xi)^2).
Tail |xi| >= Xi: |T-hat| <= 1/(2 pi^2 eta xi^2) and the Laplace term dominates it (analytic).
Body [0, Xi]: grid with step d, Lipschitz bound |g-hat'| <= 2 pi int |t| g <= Lip; we require
grid-min > Lip*d/2 + 1e-9 (float slack; float64 sin error ~1e-15).
"""
import numpy as np
eta, eps = 1e-4, 1e-3

def That(xi):
    a = 2 * np.pi * (1 + eta) * xi; b = 2 * np.pi * eta * xi
    sa = np.where(a == 0, 1.0, np.sin(a) / np.where(a == 0, 1, a))
    sb = np.where(b == 0, 1.0, np.sin(b) / np.where(b == 0, 1, b))
    return 2 * (1 + eta) * sa * sb

xs = np.linspace(0.70, 0.73, 300001)
c = -That(xs).min() + 2e-4
Xi2 = 1.0 / (2 * np.pi**2 * eta * c - 4 * np.pi**2 * eps**2)
assert 2 * np.pi**2 * eta * c > 4 * np.pi**2 * eps**2
Xi = np.sqrt(Xi2) + 1
# Lipschitz: int|t|T <= (1+2eta)*2(1+eta); int |t| c Lap = c*eps
Lip = 2 * np.pi * ((1 + 2 * eta) * 2 * (1 + eta) + c * eps)
d = 1e-6
gmin = np.inf
for s in np.arange(0, Xi, 1.0):
    xi = np.arange(s, min(s + 1.0, Xi) + d, d)
    gmin = min(gmin, (That(xi) + c / (1 + (2 * np.pi * eps * xi)**2)).min())
need = Lip * d / 2 + 1e-9
print(f'c={c:.8f}  Xi={Xi:.2f}  grid-min ghat={gmin:.3e}  needed>{need:.3e}  ok={gmin > need}')
ratio = 1.0 / (2 * (1 + eta) + c)
print(f'feasible m / int g = {ratio:.8f}   (paper/LP value 0.41076749)')
