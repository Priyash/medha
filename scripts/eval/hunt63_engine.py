"""Budgeted engine for problem 6.3 (second autocorrelation, lower bound, MAXIMISE Q) -- helper of basin_hunt_6_3.py.

The 6.4(b) engine (medha/discovery/seeds/signed_search_engine.py, with basin_hunt2_64b's FastEngine speed-ups) adapted to
non-negative heights and maximisation:

    a = x^2 (heights stay >= 0),  c = a (*) a,  u = c / sum c,  N = 2 sum u^2 + sum u_k u_{k+1},  r = 2n u,
    Q = 2n N / (3 max r)  (exactly the step-function formula of medha/discovery/problems/second_autocorrelation.py),
    minimised:  F_beta(x) = log LSE_beta(r) - log N  (LSE_beta >= max r, so exp(-F) * 2n / 3 <= Q).

Engine63.polish(a, beta_min, beta_max, stages, iters, fill) runs L-BFGS (compact representation, 4 real FFTs at a
5-smooth length) on F_beta with beta rising geometrically over the stages; cells below fill * mean(a) are refilled
first (zero heights have zero gradient under a = x^2). It returns the best heights met (by the TRUE Q) and their Q.
Budget in units: one objective+gradient evaluation at length m costs m / unit_n units (unit_n = 600 as for 6.4(b)).
Every evaluated point is offered to best(); BudgetSpent (a BaseException) is raised inside a call when the units or the
deadline run out.
"""

from __future__ import annotations

import math
import time

import numpy as np
from scipy.linalg.lapack import dtrtrs

UNIT_N = 600


class BudgetSpent(BaseException):
    pass


_FL = {}


def fast_len_235(m):
    """The smallest 5-smooth integer >= m."""
    if m in _FL:
        return _FL[m]
    best = 1 << max(0, (m - 1).bit_length())
    p5 = 1
    while p5 < 2 * m:
        p35 = p5
        while p35 < 2 * m:
            v = p35
            while v < m:
                v *= 2
            best = min(best, v)
            p35 *= 3
        p5 *= 5
    _FL[m] = best
    return best


def q_of(a):
    """Q of non-negative heights in float (FFT, as the problem's scorer)."""
    a = np.asarray(a, dtype=np.float64)
    a = a / a.max()
    n = a.size
    if n <= 4096:
        c = np.convolve(a, a)
    else:
        L = fast_len_235(2 * n - 1)
        F = np.fft.rfft(a, L)
        c = np.fft.irfft(F * F, L)[: 2 * n - 1]
    c = np.maximum(c, 0.0)
    return float((2 * (c @ c) + c[:-1] @ c[1:]) / (3 * c.sum() * c.max()))


def cell_resample(x, m):
    """The same step function on m equal cells (np.repeat when m is a multiple of len(x))."""
    x = np.asarray(x, dtype=np.float64)
    k = x.size
    m = int(m)
    if m == k:
        return x.copy()
    if m % k == 0:
        return np.repeat(x, m // k)
    cum = np.concatenate(([0.0], np.cumsum(x))) / k
    return np.maximum(np.diff(np.interp(np.linspace(0.0, 1.0, m + 1), np.linspace(0.0, 1.0, k + 1), cum)) * m, 0.0)


class Engine63:
    def __init__(self, start, units=1e18, deadline=float("inf"), unit_n=UNIT_N, seed=0):
        a = self._check(start)
        self.start = a.copy()
        self.n = int(a.size)
        self.unit_n = unit_n
        self._units, self._used, self._deadline = float(units), 0.0, deadline
        self._capped = False
        self.evals = 0
        self.polishes = 0
        self.rng = np.random.default_rng(seed)
        self._best_a, self._best_q = a.copy(), q_of(a)
        self._start_q = self._best_q

    @staticmethod
    def _check(x):
        a = np.array(x, dtype=np.float64).ravel()
        if a.size < 2 or not np.all(np.isfinite(a)):
            raise ValueError("bad heights")
        a = np.abs(a)
        if not a.max() > 0:
            raise ValueError("all-zero heights")
        return a / a.max()

    def _charge(self, m):
        if self._used >= self._units:
            raise BudgetSpent
        if time.time() > self._deadline:
            self._capped = True
            raise BudgetSpent
        self._used += m / self.unit_n

    def _offer(self, x, q):
        if q > self._best_q:
            a = x * x
            self._best_q, self._best_a = float(q), a / a.max()

    def _fg(self, x, beta):
        self._charge(x.size)
        self.evals += 1
        n = x.size
        L = fast_len_235(2 * n - 1)
        a = x * x
        F = np.fft.rfft(a, L)
        c = np.fft.irfft(F * F, L)[: 2 * n - 1]
        np.maximum(c, 0.0, out=c)
        S = c.sum()
        u = c / S
        N = 2 * (u @ u) + u[:-1] @ u[1:]
        r = (2 * n) * u
        m = r.max()
        e = np.exp(beta * (r - m))
        Z = e.sum()
        Lse = m + math.log(Z) / beta
        w = e / Z
        du = 4 * u
        du[1:] += u[:-1]
        du[:-1] += u[1:]
        G = ((2 * n) * (w - (w @ u)) / Lse - (du - 2 * N) / N) / S
        ga = 2 * np.fft.irfft(np.fft.rfft(G, L) * np.conj(F), L)[:n]
        return math.log(Lse) - math.log(N), ga * 2 * x, (2 * n) * N / (3 * m)

    def _lbfgs(self, x, beta, iters, mem=30):
        f, g, q0 = self._fg(x, beta)
        self._offer(x, q0)
        n = x.size
        Sb, Yb = np.empty((mem, n)), np.empty((mem, n))
        SY, YY = np.empty((mem, mem)), np.empty((mem, mem))
        k = 0
        best_q, best_x = q0, x.copy()
        for _ in range(iters):
            if k:
                S, Y = Sb[:k], Yb[:k]
                gam = SY[k - 1, k - 1] / YY[k - 1, k - 1]
                uu = S @ g
                ww = gam * (Y @ g)
                R = np.triu(SY[:k, :k])
                qq = dtrtrs(R, uu)[0]
                tt = dtrtrs(R, np.diag(SY[:k, :k]) * qq + gam * (YY[:k, :k] @ qq) - ww, trans=1)[0]
                p = gam * g + tt @ S - gam * (qq @ Y)
            else:
                p = g * (1e-3 / max(1e-30, np.abs(g).max()) * max(1e-30, np.abs(x).max()))
            d, gd = -p, -(g @ p)
            if not gd < 0:
                k = 0
                d = -g * (1e-3 / max(1e-30, np.abs(g).max()) * max(1e-30, np.abs(x).max()))
                gd = g @ d
            t_ = 1.0
            for _ in range(30):
                xn = x + t_ * d
                fn, gn, qn = self._fg(xn, beta)
                if fn <= f + 1e-4 * t_ * gd:
                    break
                t_ *= 0.5
            else:
                if not k:
                    break
                k = 0
                continue
            s_, y_ = xn - x, gn - g
            sy = s_ @ y_
            if sy > 1e-12 * math.sqrt((s_ @ s_) * (y_ @ y_)):
                if k == mem:
                    Sb[:-1], Yb[:-1] = Sb[1:].copy(), Yb[1:].copy()
                    SY[:-1, :-1], YY[:-1, :-1] = SY[1:, 1:].copy(), YY[1:, 1:].copy()
                    k -= 1
                Sb[k], Yb[k] = s_, y_
                S, Y = Sb[:k + 1], Yb[:k + 1]
                SY[:k + 1, k] = S @ y_
                SY[k, :k + 1] = Y @ s_
                YY[:k + 1, k] = Y @ y_
                YY[k, :k + 1] = YY[:k + 1, k]
                k += 1
            x, f, g = xn, fn, gn
            if qn > best_q:
                best_q, best_x = qn, x.copy()
                self._offer(x, qn)
        return x, best_x, best_q

    # ----------------------------------------------------------------------------------------------- public API
    def units_left(self):
        return max(0.0, self._units - self._used)

    def best(self):
        return self._best_a.copy(), float(self._best_q)

    def score(self, a):
        a = self._check(a)
        self._charge(0.05 * a.size)
        q = q_of(a)
        if q > self._best_q:
            self._best_q, self._best_a = q, a.copy()
        return q

    def refill(self, a, fill):
        a = np.array(a, dtype=np.float64)
        if fill > 0:
            mu = a.mean()
            z = a < fill * mu
            a[z] = fill * mu * (0.5 + self.rng.random(int(z.sum())))
        return a

    def polish(self, a, beta_min=30.0, beta_max=1e8, stages=16, iters=400, fill=0.0):
        a = self._check(a)
        a = self.refill(a / a.mean(), fill)
        self.polishes += 1
        x = np.sqrt(a)
        best_x, best_q = x.copy(), q_of(a)
        self._offer(x, best_q)
        for beta in np.geomspace(beta_min, beta_max, max(1, int(stages))):
            x, bx, bq = self._lbfgs(x, float(beta), int(iters))
            if bq > best_q:
                best_q, best_x = bq, bx.copy()
            x = x / math.sqrt(float(np.mean(x * x)))     # keep the scale O(1) (F is scale-free)
        b = best_x * best_x
        return b / b.max(), float(best_q)
