"""The seed program for problem 6.2 (the first autocorrelation inequality): our L-BFGS search, self-contained.

This file is not imported by the loop. Its TEXT is the starting program the discovery loop evolves (Problem.seed_program),
so it must run alone inside medha.core.runner:
- numpy, math and time only;
- it must return within budget_s;
- it must return a valid construction even when the budget is tiny (the 2 s smoke stage).

It is the method of scripts/eval/lbfgs_6_2.py: L-BFGS on a log-sum-exp of the normalised autoconvolution, heights a = x^2,
zero heights refilled (a zero height has zero gradient under a = x^2 and could never come back), restart kicks, and
continuation in n (repeating every height doubles n and leaves the score unchanged). From scratch it reaches about
1.5062 within minutes on one core, the bar the LLM loop must beat (research/DISCOVERY_PLAN.md, session 2).
"""

import math
import time

import numpy as np

N_MAX = 32768          # continuation stops here (memory and time per step grow with n)


def search(best, budget_s, seed):
    t_end = time.time() + 0.9 * budget_s
    rng = np.random.default_rng(seed)
    a = np.array(best, dtype=float)
    a = np.where(np.isfinite(a) & (a > 0), a, 0.0)
    if a.sum() <= 0:
        a = np.ones(600)
    state = {}

    def setup(n_):
        state["n"], state["size"] = n_, 1 << (2 * n_).bit_length()

    setup(len(a))

    def conv(v):
        n, size = state["n"], state["size"]
        f = np.fft.rfft(v, size)
        return np.fft.irfft(f * f, size)[: 2 * n - 1]

    def corr(w, v):                               # g_j = sum_k w_k v_{k-j}
        n, size = state["n"], state["size"]
        return np.fft.irfft(np.fft.rfft(w, size) * np.fft.rfft(v[::-1], size), size)[n - 1: 2 * n - 1]

    def score(v):
        return 2 * state["n"] * conv(v).max() / v.sum() ** 2

    def fg(x, beta):
        n = state["n"]
        v = x * x
        s = v.sum()
        c = conv(v)
        r = 2 * n * c / s ** 2
        m = r.max()
        e = np.exp(beta * (r - m))
        z = e.sum()
        w = e / z
        ga = (2 * n / s ** 2) * (2 * corr(w, v) - 2 * (w @ c) / s)
        return m + math.log(z) / beta, ga * 2 * x, m

    def lbfgs(x, beta, iters):
        f, g, _ = fg(x, beta)
        S, Y = [], []
        bx, br = x, score(x * x)
        for _ in range(iters):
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
            d = -q
            gd = g @ d
            if gd >= 0:
                S, Y = [], []
                d = -g * 1e-3 / max(1e-30, np.abs(g).max())
                gd = g @ d
            t = 1.0
            for _ in range(30):
                xn = x + t * d
                fn, gn, rn = fg(xn, beta)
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
                if len(S) > 30:
                    S.pop(0)
                    Y.pop(0)
            x, f, g = xn, fn, gn
            if rn < br:
                bx, br = x.copy(), rn
        return bx, br

    def refill(v, fill=0.02):
        v = v / v.mean()
        z = v < fill
        v[z] = fill * (0.5 + rng.random(z.sum()))
        return v

    t_start = time.time()
    best_a, best_r = a.copy(), score(a)
    kick = lambda v: refill(v.copy()) * np.exp(0.01 * rng.standard_normal(len(v)))   # noqa: E731  refill zeros, small kick
    cur = kick(a)                                 # a little noise: a constant start is stationary
    betas = np.geomspace(3e2, 1e8, 14)            # to 1e8: at 1e6 the smoothing still biases the optimum
    first, last_r, doubled = True, best_r, False
    while time.time() < t_end:
        x = np.sqrt(cur)
        x /= math.sqrt((x * x).sum())
        for beta in (betas if first else betas[betas >= 3e3]):
            x, r = lbfgs(x, beta, 300)
            if r < best_r:
                best_a, best_r = (x * x).copy(), r
            if time.time() > t_end:
                break
        first = False
        stalled = last_r - best_r < 1e-5 * best_r
        left = t_end - time.time()
        # continuation: once this resolution has stalled and at least 40% of the budget is left, double n (np.repeat keeps
        # the score) and go on at the finer resolution; otherwise restart at this resolution
        if stalled and not doubled and state["n"] * 2 <= N_MAX and left > 0.4 * (t_end - t_start):
            doubled = True                        # at most once per call: n grows by 2x per generation, not per stall
            best_a = np.repeat(best_a, 2)
            setup(len(best_a))
            best_r = score(best_a)
            first = True
        last_r = best_r
        cur = kick(best_a)
    return (best_a / best_a.max()).tolist()
