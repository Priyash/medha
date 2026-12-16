"""A stronger no-LLM optimiser for problem 6.2: smoothed descent, then a Newton-type minimax polish, with continuation in n.

    python scripts/eval/optimise_6_2.py --n 150 --levels 3 --seconds 240 --seed 0 --out /tmp/best62.json

Three stages, each scored by the problem's exact scorer:
  1. smooth: Adam on a log-sum-exp (soft maximum) of the autoconvolution, sharpened over time (scripts/eval/baseline_6_2.py);
  2. polish: the minimax "Newton-type" step that Matolcsi and Vinuesa (2010) describe and the AlphaEvolve maths paper
     quotes in one line ("select an intelligent direction in which to perturb a candidate f, then move optimally in that
     direction", L756-758 of research/paper's text). Here:
       direction   the steepest descent direction of the maximum (Demyanov): minus the minimum-norm point of the convex
                   hull of the active knots' gradients (Frank-Wolfe with away steps), kept inside the simplex
       step        exact: along a + s d, every knot is a parabola c_k + 2s (a*d)_k + s^2 (d*d)_k (the sum stays 1), so
                   the maximum of parabolas is minimised over s on a fine grid, then refined
  3. continuation: double n by repeating every height (the function, and so the score, is unchanged), then smooth and
     polish again at the finer resolution.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from medha.discovery.problems import get  # noqa: E402

P = get("6.2")


def score(a: np.ndarray) -> float:
    return P.evaluate(a.tolist()).value


def ratio_fast(a: np.ndarray) -> float:
    return 2 * len(a) * np.convolve(a, a).max() / a.sum() ** 2


# ------------------------------------------------------------------ stage 1: smoothed descent
def smooth(a0: np.ndarray, seconds: float, lr: float = 0.005, beta0: float = 50.0) -> np.ndarray:
    n = len(a0)
    x = np.sqrt(np.maximum(a0, 0) / a0.sum())
    x = x / np.sqrt((x * x).sum())
    m, v = np.zeros(n), np.zeros(n)
    best, best_a, it, t0 = ratio_fast(a0), a0.copy(), 0, time.time()
    while time.time() - t0 < seconds:
        it += 1
        beta = beta0 * (1 + it / 100) ** 0.75 * n / 200
        a = x * x
        s = a.sum()
        a = a / s
        c = np.convolve(a, a) * 2 * n
        w = np.exp(beta * (c - c.max()))
        w /= w.sum()
        g_a = 4 * n * np.correlate(w, a, "valid")
        g = (g_a - (g_a * a).sum()) / s * 2 * x
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
        x -= lr * m / (np.sqrt(v) + 1e-12)
        if it % 25 == 0:
            r = ratio_fast(x * x)
            if r < best:
                best, best_a = r, (x * x) / (x * x).sum()
    return best_a


# ------------------------------------------------------------------ stage 2: Newton-type minimax polish
def min_norm_point(G: np.ndarray, iters: int = 300) -> np.ndarray:
    """The minimum-norm point of the convex hull of the rows of G (Frank-Wolfe with away steps)."""
    k = G.shape[0]
    lam = np.full(k, 1.0 / k)
    for _ in range(iters):
        x = lam @ G
        grad = G @ x                                    # d/dlam of |x|^2 / 2
        i, j = int(np.argmin(grad)), int(np.argmax(np.where(lam > 0, grad, -np.inf)))
        d_fw = G[i] - x
        d_aw = x - G[j]
        if -grad[i] + x @ x >= grad[j] - x @ x:         # Frank-Wolfe step toward vertex i
            d, gmax = d_fw, 1.0
            step_to = i
        else:                                            # away step from vertex j
            d, gmax = d_aw, lam[j] / max(1e-15, 1 - lam[j])
            step_to = -1 - j
        dd = d @ d
        if dd < 1e-30:
            break
        g = min(gmax, max(0.0, -(x @ d) / dd))
        if step_to >= 0:
            lam *= 1 - g
            lam[step_to] += g
        else:
            j = -1 - step_to
            lam *= 1 + g
            lam[j] -= g
        lam = np.maximum(lam, 0)
        lam /= lam.sum()
        if g < 1e-12:
            break
    return lam @ G


def polish(a0: np.ndarray, seconds: float, tol: float = 1e-6) -> np.ndarray:
    a = a0 / a0.sum()
    n = len(a)
    t0 = time.time()
    rel = 1e-3                                           # how close to the maximum a knot must be to count as active
    while time.time() - t0 < seconds:
        c = np.convolve(a, a)
        top = c.max()
        active = np.flatnonzero(c >= top * (1 - rel))
        # gradient of c_k: dc_k/da_j = 2 a_{k-j}, restricted to the simplex (sum d = 0)
        G = np.zeros((len(active), n))
        for r, k in enumerate(active):
            lo, hi = max(0, k - n + 1), min(k, n - 1)
            j = np.arange(lo, hi + 1)
            G[r, j] = 2 * a[k - j]
        free = a > 1e-14
        G[:, ~free] = np.minimum(G[:, ~free], 0)         # at a zero height, only increases are allowed
        G = G - G[:, free].mean(axis=1, keepdims=True) * free
        d = -min_norm_point(G)
        d[~free] = np.maximum(d[~free], 0)
        d[free] -= d.sum() / max(1, free.sum())
        if np.abs(d).max() < 1e-14:
            rel *= 3
            if rel > 0.05:
                break
            continue
        neg = d < 0
        smax = np.min(-a[neg] / d[neg]) if neg.any() else 1.0
        lin, quad = 2 * np.convolve(a, d), np.convolve(d, d)
        ss = np.linspace(0, smax, 257)[1:]
        vals = (c[None, :] + ss[:, None] * lin[None, :] + ss[:, None] ** 2 * quad[None, :]).max(axis=1)
        i = int(np.argmin(vals))
        if vals[i] >= top * (1 - tol * 1e-3):
            rel *= 2                                      # no progress: widen the active set (a better direction)
            if rel > 0.05:
                break
            continue
        lo, hi = ss[max(0, i - 1)], ss[min(len(ss) - 1, i + 1)]
        fine = np.linspace(lo, hi, 65)
        fv = (c[None, :] + fine[:, None] * lin[None, :] + fine[:, None] ** 2 * quad[None, :]).max(axis=1)
        s = fine[int(np.argmin(fv))]
        a = np.maximum(a + s * d, 0)
        a /= a.sum()
        rel = max(1e-4, rel / 1.5)
    return a


def upsample(a: np.ndarray) -> np.ndarray:
    return np.repeat(a, 2)


def run(n: int, levels: int, seconds: float, seed: int, log=print) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = 1 + 0.1 * rng.random(n)
    per = seconds / levels
    for lvl in range(levels):
        a = smooth(a, per * 0.6)
        log(f"  n={len(a):5d} smooth  R={score(a):.6f}")
        a = polish(a, per * 0.4)
        log(f"  n={len(a):5d} polish  R={score(a):.6f}")
        if lvl < levels - 1:
            a = upsample(a)
    return a


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--levels", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=240)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    best = run(a.n, a.levels, a.seconds, a.seed)
    print(f"final n={len(best)} R={score(best):.6f}")
    if a.out:
        Path(a.out).write_text(json.dumps(best.tolist()))


if __name__ == "__main__":
    main()
