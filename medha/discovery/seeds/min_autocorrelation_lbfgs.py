"""The seed program for problem 6.6 (minimum of the autocorrelation, lower bound): our L-BFGS search, self-contained.

This file is not imported by the loop. Its TEXT is the starting program the discovery loop evolves
(Problem.seed_program), so it must run alone inside medha.core.runner:
- numpy, math and time only;
- it must return within budget_s, and return a valid construction even when the budget is tiny (the 2 s smoke stage);
- it never returns anything worse than it was given: unless its own (float) check finds a clear gain, it returns `best`
  exactly as given.

A construction is {"steps_per_unit": m, "heights": [a_0, ..., a_{n-1}]}: f = a_i on [i/m, (i+1)/m), and its score is
R = m * min_{k=0..m} c_k / (sum |a_i|)^2 with c_k = sum_i a_i a_{i+k} (medha/discovery/problems/min_autocorrelation.py).

It is the method of scripts/eval/lbfgs_6_6.py, which set the record C >= 0.410238427767 (m = 1600):
- maximise R through a soft minimum, lo - log(sum_k exp(-beta (r_k - lo))) / beta, sharpened geometrically, a = x^2;
- refill zero heights (a zero height has zero gradient under a = x^2 and could never come back), small multiplicative
  kicks between restarts;
- continuation in m: repeating every height GROW_FACTOR times multiplies m by GROW_FACTOR and leaves R unchanged
  exactly, so once a resolution stalls the search goes on at a finer one (within the problem's limits).
Differences from the script: the correlations go through the FFT (about 10x faster at m = 1600), a start that already
scores well is polished at high sharpness first instead of being thrown back to a blunt soft minimum, and the
sharpening goes further (the smoothing biases the optimum until beta is large).

Constants named MAX_* are limits (the problem's, or safety margins) and must stay as they are; the others are tunable.
"""

import math
import time

import numpy as np

MAX_STEPS = 20000            # the problem's limits: n <= MAX_STEPS, m <= MAX_STEPS_PER_UNIT
MAX_STEPS_PER_UNIT = 5000
MAX_TIME_SHARE = 0.85        # share of budget_s spent searching; the rest covers start-up, the final check, the reply
MAX_FLOAT_NOISE = 1e-12      # relative gain below which a result is not trusted over the given construction

M_MIN = 50                   # a coarser start is refined to at least this many steps per unit first
FRESH_BELOW = 0.3            # a start scoring below this runs the full sharpening schedule; above, it is polished
BETA_FIRST = 30.0            # soft-minimum sharpness: first and last stage of the full schedule
BETA_LAST = 1e7
N_BETAS = 14
BETA_RESTART = 1e3           # restarts skip the stages below this
BETA_POLISH = 1e4            # a good start is first polished with the stages from this one, without refill or kick
LBFGS_ITERS = 400            # iterations per sharpness stage
LBFGS_MEMORY = 30
FILL = 0.02                  # heights below FILL * mean are refilled before a restart
KICK = 0.02                  # log-normal multiplicative kick between restarts
STALL_TOL = 1e-7             # a round gaining less than this (relative) means this resolution has stalled
GROW_FACTOR = 2              # continuation multiplies m by this integer
GROW_LEFT = 0.4              # ... only while at least this share of the search time is left


def _parse(best):
    """(m, heights) from a construction, or None if it is not one."""
    try:
        m = int(best["steps_per_unit"])
        a = np.asarray(best["heights"], dtype=float)
    except (TypeError, KeyError, ValueError, IndexError):
        return None
    if a.ndim != 1 or len(a) < 1 or not 1 <= m <= MAX_STEPS_PER_UNIT or len(a) > MAX_STEPS:
        return None
    if not np.all(np.isfinite(a)) or not np.any(a != 0):
        return None
    return m, a


def _ratio_direct(a, m):
    """R in float64 with a direct correlation: the trustworthy check (the search itself uses the FFT)."""
    n = len(a)
    full = np.correlate(a, a, "full")[n - 1:]
    c = full[: m + 1] if m < n else np.concatenate([full, np.zeros(m + 1 - n)])
    return float(m * c.min() / np.abs(a).sum() ** 2)


class _Ops:
    """The FFT correlations at one resolution (n steps, m per unit)."""

    def __init__(self, n, m):
        self.n, self.m = n, m
        self.size = 1 << (n + m).bit_length()        # >= n + m + 1: no wrap-around for lags 0..m

    def ratio(self, a):
        spec = np.fft.rfft(a, self.size)
        c = np.fft.irfft(spec * np.conj(spec), self.size)[: self.m + 1]
        return float(self.m * c.min() / a.sum() ** 2)

    def fg(self, x, beta):
        """Minus the soft minimum of r_k = m c_k / S^2 and its gradient in x (a = x^2), and the hard minimum."""
        n, m, size = self.n, self.m, self.size
        a = x * x
        s = a.sum()
        spec = np.fft.rfft(a, size)
        c = np.fft.irfft(spec * np.conj(spec), size)[: m + 1]
        r = c * m / s ** 2
        lo = r.min()
        e = np.exp(-beta * (r - lo))
        z = e.sum()
        w = e / z
        ws = np.fft.rfft(w, size)
        fwd = np.fft.irfft(spec * np.conj(ws), size)[:n]       # sum_k w_k a_{j+k}
        bwd = np.fft.irfft(spec * ws, size)[:n]                # sum_k w_k a_{j-k}
        ga = (m / s ** 2) * (fwd + bwd) - 2 * (w @ r) / s
        return -(lo - math.log(z) / beta), -ga * 2 * x, lo


def _lbfgs(ops, x, beta, iters, t_end):
    f, g, _ = ops.fg(x, beta)
    S, Y = [], []
    bx, br = x.copy(), ops.ratio(x * x)
    for _ in range(int(iters)):
        if time.time() > t_end:
            break
        q = g.copy()
        hist = []
        for s_, y_ in reversed(list(zip(S, Y))):
            rho = 1.0 / (y_ @ s_)
            al = rho * (s_ @ q)
            hist.append((al, rho, s_, y_))
            q -= al * y_
        q *= (S[-1] @ Y[-1]) / (Y[-1] @ Y[-1]) if S else 1e-3 / max(1e-30, np.abs(g).max())
        for al, rho, s_, y_ in reversed(hist):
            q += s_ * (al - rho * (y_ @ q))
        d, gd = -q, -(g @ q)
        if gd >= 0:
            S, Y = [], []
            d = -g * 1e-3 / max(1e-30, np.abs(g).max())
            gd = g @ d
        t = 1.0
        for _ in range(30):
            xn = x + t * d
            fn, gn, rn = ops.fg(xn, beta)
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
            if len(S) > max(1, int(LBFGS_MEMORY)):
                S.pop(0)
                Y.pop(0)
        x, f, g = xn, fn, gn
        if rn > br:
            bx, br = x.copy(), rn
    return bx, br


def search(best, budget_s, seed):
    t_start = time.time()
    t_end = t_start + MAX_TIME_SHARE * budget_s
    rng = np.random.default_rng(seed)
    given = _parse(best)
    if given is None:                                    # not a construction: start from a flat support of 1.6
        m0, a0 = 50, 1 + 0.3 * rng.random(80)
        start = float("-inf")
    else:
        m0, a0 = given
        start = _ratio_direct(a0, m0)
    m, a = m0, np.maximum(a0, 0.0)                       # a = x^2 covers non-negative heights only
    if a.sum() <= 0:
        m, a = 50, 1 + 0.3 * rng.random(80)
    if m < M_MIN:                                        # repeating every step k times keeps R and refines m
        k = int(math.ceil(M_MIN / m))
        while k > 1 and (m * k > MAX_STEPS_PER_UNIT or len(a) * k > MAX_STEPS):
            k -= 1
        a, m = np.repeat(a, k), m * k
    ops = _Ops(len(a), m)
    best_a, best_m, best_r = a.copy(), m, ops.ratio(a)
    betas = np.geomspace(BETA_FIRST, BETA_LAST, max(2, int(N_BETAS)))
    polish = best_r >= FRESH_BELOW
    first = True
    while time.time() < t_end:
        round_start = best_r
        if polish:                                       # a good start: sharpen it further before any restart
            v, stages = best_a.copy(), betas[betas >= BETA_POLISH]
        else:
            v = best_a / best_a.mean()
            z = v < FILL
            v[z] = FILL * (0.5 + rng.random(int(z.sum())))
            if not first:
                v *= np.exp(KICK * rng.standard_normal(len(v)))
            stages = betas if first else betas[betas >= BETA_RESTART]
        polish, first = False, False
        x = np.sqrt(v)
        x /= math.sqrt((x * x).sum())
        for beta in stages:
            x, r = _lbfgs(ops, x, beta, LBFGS_ITERS, t_end)
            if r > best_r:
                best_a, best_r = x * x, r
            if time.time() > t_end:
                break
        # continuation: once this resolution has stalled and enough time is left, repeat every step (R is unchanged)
        grow = max(2, int(GROW_FACTOR))
        stalled = best_r - round_start < STALL_TOL * abs(best_r)
        roomy = best_m * grow <= MAX_STEPS_PER_UNIT and len(best_a) * grow <= MAX_STEPS
        if stalled and roomy and t_end - time.time() > GROW_LEFT * (t_end - t_start):
            best_a, best_m = np.repeat(best_a, grow), best_m * grow
            ops = _Ops(len(best_a), best_m)
            best_r = ops.ratio(best_a)
            polish = True                                # the finer copy is the same function: polish it first
    out = best_a / best_a.max()
    if given is not None and not _ratio_direct(out, best_m) > start + MAX_FLOAT_NOISE * abs(start):
        return best                                      # no clear gain: the given construction, untouched
    return {"steps_per_unit": int(best_m), "heights": out.tolist()}
