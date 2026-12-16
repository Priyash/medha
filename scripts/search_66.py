"""No-LLM search for Problem 6.6: maximise m * min_{k=0..m} c_k / (sum a)^2 over non-negative step heights.

Smooth surrogate: soft-min (log-sum-exp at inverse temperature beta, raised during the run) of the lags c_0..c_m,
maximised by projected gradient ascent with Adam on the simplex {a >= 0, sum a = 1}; restarts mix the best-so-far with
noise. The best construction (by the float score) is certified with the exact scorer at the end.

usage: search_66.py OUT.json --m 100 --support 1.5 --minutes 5 --seed 0 [--init arcsine|flat|FILE]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medha.discovery.problems.min_autocorrelation import (MinAutocorrelation66, arcsine_heights,  # noqa: E402
                                                          float_ratio)


def lags(a: np.ndarray, m: int) -> np.ndarray:
    n = len(a)
    c = np.correlate(a, a, mode="full")[n - 1:]
    return c[: m + 1] if m < n else np.concatenate([c, np.zeros(m + 1 - n)])


def grad_of_weighted_lags(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """d/da of sum_k w_k c_k, with c_k = sum_i a_i a_{i+k}: sum_k w_k (a_{i+k} + a_{i-k})."""
    n = len(a)
    full = np.zeros(n)
    full[: min(n, len(w))] = w[: n]
    fwd = np.correlate(a, full, mode="full")[n - 1: 2 * n - 1]      # sum_k w_k a_{i+k}
    bwd = np.convolve(a, full)[:n]                                    # sum_k w_k a_{i-k}
    return fwd + bwd


def project_simplex(v: np.ndarray) -> np.ndarray:
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1.0
    idx = np.arange(1, len(v) + 1)
    rho = np.nonzero(u - css / idx > 0)[0][-1]
    return np.maximum(v - css[rho] / (rho + 1), 0.0)


def optimise(a: np.ndarray, m: int, iters: int, beta0: float, beta1: float, lr: float, rng) -> np.ndarray:
    a = project_simplex(a)
    mom = np.zeros_like(a)
    var = np.zeros_like(a)
    best, best_val = a.copy(), m * lags(a, m).min()
    for it in range(iters):
        beta = beta0 * (beta1 / beta0) ** (it / max(1, iters - 1))
        c = m * lags(a, m)
        z = -beta * (c - c.min())
        w = np.exp(z)
        w /= w.sum()
        g = m * grad_of_weighted_lags(a, w)
        mom = 0.9 * mom + 0.1 * g
        var = 0.999 * var + 0.001 * g * g
        step = lr * mom / (np.sqrt(var / (1 - 0.999 ** (it + 1))) + 1e-12) / (1 - 0.9 ** (it + 1))
        a = project_simplex(a + step / len(a))
        val = m * lags(a, m).min()
        if val > best_val:
            best, best_val = a.copy(), val
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--m", type=int, default=100)
    ap.add_argument("--support", type=float, default=1.5)
    ap.add_argument("--minutes", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default="arcsine")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    m = args.m
    n = int(round(args.support * m))
    if args.init == "arcsine":
        a = np.array(arcsine_heights(m, 1.02))
        a = np.concatenate([np.zeros((n - len(a)) // 2), a, np.zeros(n - len(a) - (n - len(a)) // 2)])
    elif args.init == "flat":
        a = np.ones(n)
    else:
        prev = json.loads(Path(args.init).read_text())
        src, pm = np.asarray(prev["heights"], float), prev["steps_per_unit"]
        if m % pm == 0:                                   # the same function on a finer grid
            a = np.repeat(src, m // pm)
        else:
            a = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(src)), src)
        n = len(a)
    a = a / a.sum()
    best = a.copy()
    best_val = float_ratio(best, m)
    t0 = time.time()
    rounds = 0
    while time.time() - t0 < args.minutes * 60:
        if rounds:                                        # multiplicative noise, plus a few revived zero steps
            start = best * np.exp(rng.normal(0, 0.05, len(best)))
            revive = rng.random(len(best)) < 0.05
            start[revive] += rng.random(int(revive.sum())) * best.max() * 0.3
        else:
            start = best
        cand = optimise(start, m, 1500, 20.0, 2000.0, 0.02 if rounds else 0.05, rng)
        val = float_ratio(cand, m)
        rounds += 1
        if val > best_val:
            best, best_val = cand, val
            print(f"[{time.time() - t0:6.0f}s] round {rounds}: {best_val:.6f}", flush=True)
    score = MinAutocorrelation66().evaluate({"steps_per_unit": m, "heights": [float(x) for x in best]})
    print("exact:", score)
    Path(args.out).write_text(json.dumps({"problem": "6.6", "steps_per_unit": m,
                                          "heights": [float(x) for x in best], "score": score.value,
                                          "valid": score.valid, "method": "soft-min projected Adam, " + str(vars(args))}))


if __name__ == "__main__":
    main()
