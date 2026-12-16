"""Problem 6.6 (lower bound), the 6.2 method ported: L-BFGS on a smoothed minimum, zero-refill, continuation, any support.

    python scripts/eval/lbfgs_6_6.py --m 50 --support 1.6 --seconds 120 --seed 0 --out /tmp/r.json
    python scripts/eval/lbfgs_6_6.py --init data/constructions/6.6_medha_m100.json --m 200 --seconds 600 --out /tmp/r.json

f = sum_i a_i 1[i/m, (i+1)/m) with n = support * m steps. The bound is R(a) = min_{k=0..m} c_k * m / (sum a)^2, where
c_k = sum_i a_i a_{i+k} (exact at the knots, which is where g attains its minimum on [0, 1]; see verify_6_6.py).
- Maximise R through a soft minimum, -log(sum_k exp(-beta r_k)) / beta, sharpened geometrically, with a = x^2.
- Refill zero heights (they can never come back under a = x^2) and apply small multiplicative kicks between restarts.
- --init continues from a construction: an integer multiple of its m repeats every step, which leaves R unchanged.
Every result is re-scored by the problem's exact scorer (medha/discovery/problems/min_autocorrelation.py).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from medha.discovery.problems import get  # noqa: E402

P = get("6.6")


def lags(a: np.ndarray, m: int) -> np.ndarray:
    full = np.correlate(a, a, "full")                    # full[n-1+k] = sum_i a_i a_{i+k}
    n = len(a)
    return full[n - 1: n + m]


def ratio(a: np.ndarray, m: int) -> float:
    return float(lags(a, m).min() * m / a.sum() ** 2)


def fg(x: np.ndarray, m: int, beta: float):
    """Value and gradient (in x) of minus the soft minimum of r_k = c_k m / S^2, plus the hard minimum."""
    a = x * x
    s = a.sum()
    c = lags(a, m)
    r = c * m / s ** 2
    lo = r.min()
    e = np.exp(-beta * (r - lo))
    z = e.sum()
    w = e / z
    soft = lo - math.log(z) / beta
    n = len(a)
    wk = np.zeros(n)                                     # weights on lags 0..m, zero beyond
    wk[: min(n, m + 1)] = w[: min(n, m + 1)]
    # d c_k / d a_j = a_{j+k} + a_{j-k}  (and 2 a_j for k = 0)
    fwd = np.correlate(a, wk, "full")[n - 1: 2 * n - 1]  # sum_k w_k a_{j+k}
    bwd = np.convolve(a, wk)[:n]                         # sum_k w_k a_{j-k}
    ga = (m / s ** 2) * (fwd + bwd) - 2 * (w @ r) / s
    return -soft, -ga * 2 * x, lo


def lbfgs(x, m, beta, iters, deadline):
    f, g, _ = fg(x, m, beta)
    S, Y = [], []
    bx, br = x.copy(), ratio(x * x, m)
    for _ in range(iters):
        if time.time() > deadline:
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
            fn, gn, rn = fg(xn, m, beta)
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
        if rn > br:
            bx, br = x.copy(), rn
    return bx, br


def run(a0, m, seconds, seed, fill=0.02, kick=0.02, log=print):
    rng = np.random.default_rng(seed)
    deadline = time.time() + seconds
    best = np.asarray(a0, float)
    best_r = ratio(best, m)
    betas = np.geomspace(30, 3e5, 12)
    first = True
    while time.time() < deadline:
        a = best / best.mean()
        z = a < fill
        a[z] = fill * (0.5 + rng.random(z.sum()))
        if not first:
            a *= np.exp(kick * rng.standard_normal(len(a)))
        x = np.sqrt(a)
        for beta in (betas if first else betas[betas >= 1e3]):
            x, r = lbfgs(x, m, beta, 400, deadline)
            if r > best_r:
                best, best_r = x * x, r
                log(f"  R={best_r:.6f}")
            if time.time() > deadline:
                break
        first = False
    return best, best_r


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--m", type=int, default=50, help="steps per unit")
    ap.add_argument("--support", type=float, default=1.6, help="support length, when not starting from --init")
    ap.add_argument("--init", default=None, help="a construction JSON to continue from")
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--fill", type=float, default=0.02)
    ap.add_argument("--kick", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    A = ap.parse_args()
    rng = np.random.default_rng(A.seed)
    if A.init:
        d = json.loads(Path(A.init).read_text())
        src, pm = np.asarray(d["heights"], float), int(d["steps_per_unit"])
        if A.m % pm:
            sys.exit(f"--m must be a multiple of the construction's {pm} steps per unit")
        a0 = np.repeat(src, A.m // pm)
    else:
        a0 = 1 + 0.3 * rng.random(int(round(A.support * A.m)))
    a, r = run(a0, A.m, A.seconds, A.seed, A.fill, A.kick, log=lambda s: print(s, flush=True))
    a = a / a.max()
    exact = P.evaluate({"steps_per_unit": A.m, "heights": a.tolist()})
    Path(A.out).write_text(json.dumps({"problem": "6.6", "steps_per_unit": A.m, "heights": a.tolist(),
                                       "score": exact.value, "method": "lbfgs_6_6 " + str(vars(A))}))
    print(f"final m={A.m} n={len(a)} support={len(a) / A.m:g} R={exact.value:.9f} (exact)")


if __name__ == "__main__":
    main()
