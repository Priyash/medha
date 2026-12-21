# ------------------------------------------------------------------------------------------------- the fixed engine
# Problem 6.4(b), search-program mode (problems/signed_search.py): minimise R_b(a) = 2n max(a (*) a) / (sum a)^2 over
# step heights a (any sign). This part is FIXED (identical in every run and every arm); only strategy(eng, rng) below the
# EVOLVE-BLOCK marker changes. The engine owns the objective, the optimiser and the budget:
#
#   eng.start                 the case's start heights (a numpy array; a converged local optimum in graded cases)
#   eng.n                     its number of heights
#   eng.polish(x, beta_min=30.0, beta_max=1e8, stages=16, iters=400) -> (heights, value)
#                             L-BFGS on the log-sum-exp soft maximum of r = 2n (x (*) x) / (sum x)^2, its sharpness rising
#                             geometrically over `stages` stages from beta_min to beta_max, at most `iters` steps a stage;
#                             returns the best heights it met and their R_b
#   eng.score(x) -> value     R_b of x (cheap)
#   eng.autoconv(x) -> r      the normalised autoconvolution r = 2n (x (*) x) / (sum x)^2, 2n - 1 values (max r = R_b)
#   eng.resample(x, m)        the same step function on m equal steps (np.repeat when m is a multiple of len(x)); free
#   eng.best() -> (heights, value)   the best heights any polish or score has met so far (the program's result)
#   eng.units_left()          the budget left
#
# The budget is counted in UNITS, not seconds: one objective-and-gradient evaluation of heights of length m costs
# m / unit_n units (a polish step costs one or more: the line search evaluates again when it backtracks), a score or
# autoconv costs score_cost * m / unit_n. When the units are spent (or, as a safety cap, MAX_TIME_SHARE of the wall-clock
# budget has passed) the engine raises BudgetSpent inside the call; search() catches it and returns eng.best(), so a
# strategy may simply loop forever. Every height vector the engine evaluates is offered to eng.best(): nothing found is
# lost when the budget ends mid-polish. R_b does not depend on the scale (or sign) of x.

import math
import time

import numpy as np

unit_n = 600
score_cost = 0.05
MAX_N = 4800
MAX_TIME_SHARE = 0.9
units_default = 20000


class BudgetSpent(BaseException):
    """The units budget (or the time cap) is spent: raised inside an engine call, caught by search(). A BaseException,
    so a strategy's `except Exception` cannot swallow it."""


class Engine:
    """The budgeted optimiser a strategy calls (see the header for the public API). Names starting with an underscore are
    the engine's own: a strategy may not use them."""

    def __init__(self, start, units, deadline):
        a = self._check(start)
        self.start = a.copy()
        self.n = int(a.size)
        self._units, self._used, self._deadline = float(units), 0.0, deadline
        self._capped = False
        self._counts = {"polishes": 0, "scores": 0, "autoconvs": 0, "evals": 0, "improvements": 0}
        self._ffts = {}
        self._best_x, self._best_v = a.copy(), math.inf
        self._best_v = self._value(a)
        self._start_v = self._best_v

    # ---------------------------------------------------------------------------------------------- internals
    @staticmethod
    def _check(x):
        a = np.array(x, dtype=np.float64).ravel()
        if a.size < 2 or a.size > MAX_N:
            raise ValueError(f"heights must have between 2 and {MAX_N} entries, not {a.size}")
        if not np.all(np.isfinite(a)):
            raise ValueError("heights must be finite")
        top = np.abs(a).max()
        if not top > 0 or abs(a.sum() / top) < 1e-9 * a.size:
            raise ValueError("heights sum to (nearly) zero")
        return a / top

    def _charge(self, m, cost):
        if self._used >= self._units:
            raise BudgetSpent
        if time.time() > self._deadline:
            self._capped = True
            raise BudgetSpent
        self._used += cost * m / unit_n

    def _size(self, m):
        s = self._ffts.get(m)
        if s is None:
            s = self._ffts[m] = 1 << (2 * m).bit_length()
        return s

    def _conv(self, a):
        s = self._size(a.size)
        F = np.fft.rfft(a, s)
        return np.fft.irfft(F * F, s)[: 2 * a.size - 1]

    def _corr(self, w, a):          # g_j = sum_k w_k a_{k-j}
        m, s = a.size, self._size(a.size)
        out = np.fft.irfft(np.fft.rfft(w, s) * np.fft.rfft(a[::-1], s), s)
        return out[m - 1: 2 * m - 1]

    def _value(self, a):
        S = a.sum()
        return float(2 * a.size * np.convolve(a, a).max() / (S * S))

    def _offer(self, a, v):
        if v < self._best_v:
            self._best_v, self._best_x = float(v), a / np.abs(a).max()
            self._counts["improvements"] += 1

    def _fg(self, a, beta):
        self._charge(a.size, 1.0)
        self._counts["evals"] += 1
        n = a.size
        S = a.sum()
        c = self._conv(a)
        r = 2 * n * c / S ** 2
        m = r.max()
        e = np.exp(beta * (r - m))
        Z = e.sum()
        f = m + math.log(Z) / beta
        w = e / Z
        g = (2 * n / S ** 2) * (2 * self._corr(w, a) - 2 * (w @ c) / S)
        return f, g, m

    def _lbfgs(self, x, beta, iters, mem=30):
        """L-BFGS with Armijo backtracking (problems/signed_refine.lbfgs); every point met is offered to best()."""
        f, g, rm = self._fg(x, beta)
        self._offer(x, rm)
        S, Y = [], []
        best_r, best_x = rm, x.copy()
        for _ in range(iters):
            p = g.copy()
            hist = []
            for s_, y_ in reversed(list(zip(S, Y))):
                rho = 1.0 / (y_ @ s_)
                al = rho * (s_ @ p)
                hist.append((al, rho, s_, y_))
                p -= al * y_
            p *= (S[-1] @ Y[-1]) / (Y[-1] @ Y[-1]) if S else 1e-3 / max(1e-30, np.abs(g).max())
            for al, rho, s_, y_ in reversed(hist):
                p += s_ * (al - rho * (y_ @ p))
            d, gd = -p, -(g @ p)
            if gd >= 0:
                S, Y = [], []
                d = -g * 1e-3 / max(1e-30, np.abs(g).max())
                gd = g @ d
            t = 1.0
            for _ in range(30):
                xn = x + t * d
                fn, gn, rn = self._fg(xn, beta)
                if fn <= f + 1e-4 * t * gd:
                    break
                t *= 0.5
            else:
                if not S:
                    break
                S, Y = [], []
                continue
            s_, y_ = xn - x, gn - g
            if s_ @ y_ > 1e-12 * math.sqrt((s_ @ s_) * (y_ @ y_)):
                S.append(s_)
                Y.append(y_)
                if len(S) > mem:
                    S.pop(0)
                    Y.pop(0)
            x, f, g = xn, fn, gn
            if rn < best_r:
                best_r, best_x = rn, x.copy()
                self._offer(x, rn)
        return x, best_x, best_r

    # ---------------------------------------------------------------------------------------------- public API
    def units_left(self):
        return max(0.0, self._units - self._used)

    def best(self):
        return self._best_x.copy(), float(self._best_v)

    def resample(self, x, m):
        b = np.array(x, dtype=np.float64).ravel()
        m = int(m)
        if m < 2 or m > MAX_N:
            raise ValueError(f"resample: m must be between 2 and {MAX_N}")
        k = b.size
        if m == k:
            return b.copy()
        if m % k == 0:
            return np.repeat(b, m // k)
        cum = np.concatenate(([0.0], np.cumsum(b))) / k
        return np.diff(np.interp(np.linspace(0.0, 1.0, m + 1), np.linspace(0.0, 1.0, k + 1), cum)) * m

    def score(self, x):
        a = self._check(x)
        self._charge(a.size, score_cost)
        self._counts["scores"] += 1
        v = self._value(a)
        self._offer(a, v)
        return v

    def autoconv(self, x):
        a = self._check(x)
        self._charge(a.size, score_cost)
        self._counts["autoconvs"] += 1
        S = a.sum()
        r = 2 * a.size * np.convolve(a, a) / (S * S)
        self._offer(a, float(r.max()))
        return r

    def polish(self, x, beta_min=30.0, beta_max=1e8, stages=16, iters=400):
        a = self._check(x)
        a = a / a.sum() * a.size
        stages = max(1, min(64, int(stages)))
        iters = max(1, min(4000, int(iters)))
        beta_min, beta_max = float(beta_min), float(beta_max)
        if not (0 < beta_min <= beta_max <= 1e12):
            raise ValueError("polish: need 0 < beta_min <= beta_max <= 1e12")
        self._counts["polishes"] += 1
        best_x, best_r = a.copy(), self._value(a)
        for beta in np.geomspace(beta_min, beta_max, stages):
            a, bx, br = self._lbfgs(a, float(beta), iters)
            if br < best_r:
                best_r, best_x = br, bx.copy()
        return best_x / np.abs(best_x).max(), float(best_r)

    def _stats(self, t0):
        return {"units": round(self._used, 1), "units_budget": self._units, "n_start": self.n,
                "n_out": int(self._best_x.size), "start_value": self._start_v, "value": self._best_v,
                "gain": self._start_v - self._best_v, "time_capped": self._capped,
                "seconds": round(time.time() - t0, 3), **self._counts}


def _start_options(best):
    """(heights, units) from search()'s `best`: {"heights": [...], "units": U} (graded cases, promotions), the engine's own
    result {"construction": [...]}, or a plain list of heights (the run's best construction)."""
    opts = best if isinstance(best, dict) else {}
    h = opts.get("heights", opts.get("construction", best if isinstance(best, (list, tuple)) else None))
    if isinstance(h, dict):
        h = h.get("heights", h.get("construction"))
    if not isinstance(h, (list, tuple)) or len(h) < 2:
        h = [1.0] * unit_n
    return list(h), float(opts.get("units", units_default))


def search(best, budget_s, seed):
    t0 = time.time()
    heights, units = _start_options(best)
    eng = Engine(heights, units, t0 + MAX_TIME_SHARE * float(budget_s))
    rng = np.random.default_rng(seed)
    error = ""
    try:
        strategy(eng, rng)
    except BudgetSpent:
        pass
    except Exception as e:                        # the strategy's bug: the best so far stands, the feedback says why
        error = f"{type(e).__name__}: {e}"[:300]
    x, v = eng.best()
    stats = eng._stats(t0)
    if error:
        stats["error"] = error
    return {"construction": [float(t) for t in x], "stats": stats}
