"""The no-LLM reference for problem 6.2: what a plain optimiser reaches on one CPU core, the bar the discovery loop must beat.

    python scripts/eval/baseline_6_2.py --n 300 --seconds 60 --seed 2

Minimises a smoothed maximum (log-sum-exp, sharpened over time) of the autoconvolution with Adam, over a = x^2 (so the
heights stay non-negative). Each check is scored by the problem's exact scorer. On 16 Dec 2026, on a Mac CPU core, 60 s:
best of 10 runs 1.51504 (n = 300); n = 200 for 30 s gave 1.51691. The 15 Dec Qwen3-4B loop reached 1.56361 in 11.5 h.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from medha.discovery.problems import get  # noqa: E402


def optimise(n: int, seconds: float, seed: int, lr: float = 0.01) -> tuple[float, np.ndarray, int]:
    p = get("6.2")
    rng = np.random.default_rng(seed)
    x = 1 + 0.1 * rng.standard_normal(n)
    m, v = np.zeros(n), np.zeros(n)
    best, best_a, it, t0 = np.inf, None, 0, time.time()
    while time.time() - t0 < seconds:
        it += 1
        beta = 20 * (1 + it / 200)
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
        if it % 50 == 0:
            r = p.evaluate((x * x).tolist()).value
            if r < best:
                best, best_a = r, (x * x).copy()
    return best, best_a, it


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--seed", type=int, default=2)
    a = ap.parse_args()
    r, _, it = optimise(a.n, a.seconds, a.seed)
    print(f"n={a.n} seconds={a.seconds:g} seed={a.seed}: R = {r:.5f} after {it} steps")


if __name__ == "__main__":
    main()
