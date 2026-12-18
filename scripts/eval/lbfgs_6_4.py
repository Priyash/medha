"""Problem 6.4 (signed f, upper bounds (a) and (b)), the 6.2 method ported: L-BFGS on a smoothed maximum, continuation.

    python scripts/eval/lbfgs_6_4.py --variant a --n 400 --seconds 120 --cycles 1000 --kick 0.01 --out /tmp/r.json
    python scripts/eval/lbfgs_6_4.py --variant a --init /tmp/r.json --mult 2 --seconds 120 --out /tmp/r2.json

R_a = 2n max|c| / (sum a)^2 and R_b = 2n max c / (sum a)^2 with c = a (*) a, heights of any sign (exact for the step
function: medha/discovery/problems/signed_autocorrelation.py). We minimise the log-sum-exp soft maximum of r = 2n c / S^2
(variant b) or of (r, -r) (variant a), sharpening beta geometrically. The heights are the variables themselves (no
a = x^2: negative values are allowed, so there is no zero trap and no refill).
- Restart cycles: an additive kick of `kick` times the RMS height, rerun from beta >= cbeta, keep only improvements.
- --mult repeats every height (the same function, the same scores, a finer grid).
- --init: a JSON list of heights, or {"heights": [...]}, or [{"name":..., "list": [...]}] (data only, never executed);
  the default start is a random positive function.
Every result is re-scored by the problem's float scorer; certification is separate (scripts/eval/verify_6_4.py).

Results (19 Dec 2026, ~14 min in all): random starts at n = 400 stall near 1.467 for (b); eight random starts at n = 50
(--kick 0.3, 6 s each) then upsampling work better. (a): the best n = 50 start (seed 13, R_a = R_b = 1.4775), --mult 8:
1.467937; --mult 2: 1.467105; --mult 2: 1.4666226 (n = 1600), certified (data/constructions/6.4a_medha_lbfgs_n1600_int.json),
below AlphaEvolve's 1.4688. (b): 1.462879 at n = 800 (6.4b_medha_lbfgs_n800_int.json): NOT below 1.45810 or 1.4557.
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

from medha.discovery.problems.signed_autocorrelation import ratios  # noqa: E402


def load_heights(path: str) -> np.ndarray:
    d = json.loads(Path(path).read_text())
    if isinstance(d, dict):
        d = d.get("heights", d.get("sequence", d.get("construction")))
    if isinstance(d, list) and d and isinstance(d[0], dict):
        d = d[0]["list"]
    return np.asarray(d, dtype=np.float64)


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


def lbfgs(x, beta, C, absolute, iters, deadline, mem=30):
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
        if rn < best_r:
            best_r, best_x = rn, x.copy()
    return x, best_x, best_r


def run(a0, seconds, betas, iters, seed, cycles, kick, cbeta, absolute, log=print):
    rng = np.random.default_rng(seed)
    idx = 0 if absolute else 1
    a = np.asarray(a0, float)
    a = a / a.sum() * len(a)
    n = len(a)
    C = Conv(n)
    t0 = time.time()
    deadline = t0 + seconds
    best_x, best_r = a.copy(), ratios(a)[idx]
    log(f"start n={n} R={best_r:.8f}")
    x = a.copy()
    for beta in betas:
        x, bx, _ = lbfgs(x, beta, C, absolute, iters, deadline)
        r = ratios(bx)[idx]
        log(f"  beta={beta:10.0f} R_best={r:.8f} t={time.time() - t0:.0f}s")
        if r < best_r:
            best_r, best_x = r, bx.copy()
        if time.time() > deadline:
            break
    for cyc in range(cycles):
        if time.time() > deadline:
            break
        a = best_x / best_x.sum() * n
        x = a + kick * math.sqrt(a @ a / n) * rng.standard_normal(n)
        bx = x
        for beta in betas[betas >= cbeta]:
            x, bx, _ = lbfgs(x, beta, C, absolute, iters, deadline)
        r = ratios(bx)[idx]
        if r < best_r:
            best_r, best_x = r, bx.copy()
            log(f" cycle {cyc} R={r:.8f} t={time.time() - t0:.0f}s")
    return best_x, best_r


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variant", choices=("a", "b"), default="a")
    ap.add_argument("--init", default=None)
    ap.add_argument("--n", type=int, default=400, help="steps of the random start (no --init)")
    ap.add_argument("--mult", type=int, default=1, help="repeat every height of the start this many times")
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--bmin", type=float, default=30)
    ap.add_argument("--bmax", type=float, default=1e8)
    ap.add_argument("--nb", type=int, default=16)
    ap.add_argument("--cycles", type=int, default=0)
    ap.add_argument("--kick", type=float, default=0.01)
    ap.add_argument("--cbeta", type=float, default=3e3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    A = ap.parse_args()
    rng = np.random.default_rng(A.seed)
    a0 = load_heights(A.init) if A.init else rng.uniform(0.5, 1.0, A.n)
    a0 = np.repeat(a0, A.mult)
    betas = np.geomspace(A.bmin, A.bmax, A.nb)
    a, r = run(a0, A.seconds, betas, A.iters, A.seed, A.cycles, A.kick, A.cbeta, A.variant == "a",
               log=lambda s: print(s, flush=True))
    a = a / np.abs(a).max()
    ra, rb = ratios(a)
    Path(A.out).write_text(json.dumps({"problem": "6.4" + A.variant, "heights": a.tolist(), "R_a_float": ra,
                                       "R_b_float": rb, "method": "lbfgs_6_4 " + str(vars(A))}))
    print(f"final n={len(a)} R_a={ra:.9f} R_b={rb:.9f} (float; certify with verify_6_4.py)", flush=True)


if __name__ == "__main__":
    main()
