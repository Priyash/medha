"""The classical refinement of problem 6.4, in process and deterministic: scripts/eval/lbfgs_6_4.py's core routine with
its wall-clock deadline replaced by iteration counts (hybrid-aware promotion, loop.py's node_promote with refine_k > 0).

What it does (the script's method, unchanged): the heights are the variables; L-BFGS (memory 30, Armijo backtracking)
on the log-sum-exp soft maximum of r = 2n (a (*) a) / (sum a)^2 (variant b; of (r, -r) for variant a), its sharpness beta
rising geometrically over `nb` stages from `bmin` to `bmax`, `iters` L-BFGS steps at most per stage; then `cycles` restart
cycles, each an additive kick of `kick` times the RMS height (seeded rng) rerun from beta >= cbeta, keeping only
improvements. The start is resampled to `n` heights (np.repeat when n is a multiple of its length, like --mult; else cell
averages of its step function, which keep the function).

Determinism: no clock decides anything. The same heights and settings give the same result on the same machine (the
budget is counted in L-BFGS steps and cycles); `max_seconds` is only a safety cap, and a result that hit it says so
(time_capped), as the engine's own results do.

Calibration (19-20 Dec 2026, results/struct3/hybrid_L.log, n = 1200 from a family fitted at 600): the 16-stage
continuation takes ~2 s and moves 1.47937 -> 1.45720; each kick cycle then takes ~1.2 s and gains ~3e-6 at first; the
20-minute run (400 cycles) ended at 1.4569358. DEFAULT_CYCLES = 60 is ~75 s on the Mac: the continuation's gain (which
separates families) plus the steepest part of the cycle gain.

The port is checked against the script (tests/test_structured.py): with the deadline far away both give the same heights
bit for bit.
"""

from __future__ import annotations

import math
import time

import numpy as np

from .signed_autocorrelation import ratios

DEFAULT_N = 1200
DEFAULT_ITERS = 400
DEFAULT_CYCLES = 60
DEFAULT_SAFETY_S = 600.0


class Conv:
    def __init__(self, n):
        self.n = n
        self.size = 1 << (2 * n).bit_length()

    def conv(self, a):
        F = np.fft.rfft(a, self.size)
        return np.fft.irfft(F * F, self.size)[: 2 * self.n - 1]

    def corr(self, w, a):  # g_j = sum_k w_k a_{k-j}
        n = self.n
        out = np.fft.irfft(np.fft.rfft(w, self.size) * np.fft.rfft(a[::-1], self.size), self.size)
        return out[n - 1: 2 * n - 1]


def fg(a, beta, C, absolute):
    """Soft max of r (or of |r|), its gradient in a, and the true max."""
    n = len(a)
    S = a.sum()
    c = C.conv(a)
    r = 2 * n * c / S ** 2
    v = np.concatenate([r, -r]) if absolute else r
    m = v.max()
    e = np.exp(beta * (v - m))
    Z = e.sum()
    f = m + math.log(Z) / beta
    w = e / Z
    if absolute:
        w = w[: len(r)] - w[len(r):]
    ga = (2 * n / S ** 2) * (2 * C.corr(w, a) - 2 * (w @ c) / S)
    return f, ga, m


def lbfgs(x, beta, C, absolute, iters, deadline=math.inf, mem=30, counter=None):
    """lbfgs_6_4.lbfgs, line for line; `counter` (a one-element list) counts the steps taken."""
    f, g, rm = fg(x, beta, C, absolute)
    S, Y = [], []
    best_r, best_x = rm, x.copy()
    for _ in range(iters):
        if time.time() > deadline:
            break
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
            fn, gn, rn = fg(xn, beta, C, absolute)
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
        if counter is not None:
            counter[0] += 1
        if rn < best_r:
            best_r, best_x = rn, x.copy()
    return x, best_x, best_r


def run(a0, betas, iters, seed, cycles, kick, cbeta, absolute, deadline=math.inf, counter=None):
    """lbfgs_6_4.run with the clock replaced by an optional deadline (default: none, so iteration counts alone decide)."""
    rng = np.random.default_rng(seed)
    idx = 0 if absolute else 1
    a = np.asarray(a0, float)
    a = a / a.sum() * len(a)
    n = len(a)
    C = Conv(n)
    best_x, best_r = a.copy(), ratios(a)[idx]
    x = a.copy()
    done = 0
    for beta in betas:
        x, bx, _ = lbfgs(x, beta, C, absolute, iters, deadline, counter=counter)
        r = ratios(bx)[idx]
        if r < best_r:
            best_r, best_x = r, bx.copy()
        if time.time() > deadline:
            break
    for _ in range(cycles):
        if time.time() > deadline:
            break
        a = best_x / best_x.sum() * n
        x = a + kick * math.sqrt(a @ a / n) * rng.standard_normal(n)
        bx = x
        for beta in betas[betas >= cbeta]:
            x, bx, _ = lbfgs(x, beta, C, absolute, iters, deadline, counter=counter)
        r = ratios(bx)[idx]
        done += 1
        if r < best_r:
            best_r, best_x = r, bx.copy()
    return best_x, best_r, done


def resample(h, n: int) -> np.ndarray:
    """n heights of the same step function: np.repeat when n is a multiple of len(h) (lbfgs_6_4's --mult), else cell
    averages of its step function on n equal steps."""
    b = np.asarray(h, dtype=float)
    m = b.size
    if n == m:
        return b.copy()
    if n % m == 0:
        return np.repeat(b, n // m)
    cum = np.concatenate(([0.0], np.cumsum(b))) / m
    return np.diff(np.interp(np.linspace(0.0, 1.0, n + 1), np.linspace(0.0, 1.0, m + 1), cum)) * n


def refine(heights, n: int = DEFAULT_N, iters: int = DEFAULT_ITERS, cycles: int = DEFAULT_CYCLES, variant: str = "b",
           seed: int = 0, kick: float = 0.01, cbeta: float = 3e3, bmin: float = 30.0, bmax: float = 1e8, nb: int = 16,
           max_seconds: float = DEFAULT_SAFETY_S) -> dict:
    """Refine heights classically (the script's defaults: --iters 400 --bmin 30 --bmax 1e8 --nb 16 --kick 0.01
    --cbeta 3e3 --seed 0). Returns {"heights" (scaled to max |a| = 1, as the script writes them), "value" (float R of the
    variant), "start_value" (R of the resampled start), "n", "iters", "cycles", "cycles_done", "lbfgs_steps", "seconds",
    "time_capped"}."""
    if variant not in ("a", "b"):
        raise ValueError("variant is 'a' or 'b'")
    t0 = time.time()
    a0 = resample(heights, int(n))
    idx = 0 if variant == "a" else 1
    start = ratios(a0)[idx]
    counter = [0]
    betas = np.geomspace(bmin, bmax, nb)
    deadline = t0 + max_seconds if max_seconds and max_seconds > 0 else math.inf
    a, r, done = run(a0, betas, int(iters), seed, int(cycles), kick, cbeta, variant == "a", deadline, counter)
    a = a / np.abs(a).max()
    seconds = time.time() - t0
    return {"heights": a.tolist(), "value": float(ratios(a)[idx]), "start_value": float(start), "n": int(a.size),
            "iters": int(iters), "cycles": int(cycles), "cycles_done": int(done), "lbfgs_steps": int(counter[0]),
            "seconds": round(seconds, 3), "time_capped": bool(time.time() > deadline)}


__all__ = ["refine", "resample", "run", "lbfgs", "fg", "Conv", "DEFAULT_N", "DEFAULT_ITERS", "DEFAULT_CYCLES"]
