"""Problem 6.3 (lower bound), the 6.2 method ported: L-BFGS on a smoothed maximum, a = x^2, refill, continuation in n.

    python scripts/eval/lbfgs_6_3.py --init data/constructions/ThetaEvolve/Results/SecondAutoCorrIneq/alphaevolve_v2_50k.json \
        --n 100000 --seconds 600 --fill 0.002 --kick 0.003 --out /tmp/r.json
    python scripts/eval/lbfgs_6_3.py --n 2000 --seconds 60 --out /tmp/r.json          # from scratch (random heights)

Q(a) = (2 sum c_k^2 + sum c_k c_{k+1}) / (3 sum c max c), c = a (*) a (exact for the step function; see
medha/discovery/problems/second_autocorrelation.py). We MINIMISE F = log LSE_beta(r) - log N, where u = c / sum c,
N = 2 sum u^2 + sum u_k u_{k+1}, r = 2n u, LSE_beta the log-sum-exp soft maximum (>= max r, so the smoothed Q is a lower
bound on the true Q). beta rises geometrically; a = x^2 keeps heights non-negative.
- Zero heights have zero gradient under a = x^2, so restarts refill them (a GENTLE refill, 0.2% of the mean, keeps the
  structure of a good construction) and apply a small multiplicative kick; a restart is kept only if it improves.
- --n larger than the start repeats every height (np.repeat): the same function f, the same Q, a finer grid.
- --init reads a JSON list of heights, a {"heights": [...]} dict, or a [{"name":..., "list": [...]}] file (ThetaEvolve's
  format; data only, never executed).
Every result is re-scored by the problem's float scorer; certification is separate (scripts/eval/verify_6_3.py).

Results (19 Dec 2026, ~19 min on one core): AlphaEvolve V2's 50,000-step construction (0.9610211) cropped to its 31,745-step
support; --mult 2 --fill 0.002 --bmin 3e4: 0.9610341 (n = 63,490); --mult 2 again with refill restarts from beta 3e4
(--cycles 100 --cbeta 3e4 --kick 0): 0.9611894, then 480 s more: 0.9613352 (n = 126,980), certified 0.9613352427
(data/constructions/6.3_medha_lbfgs_n126980_int.json). Restarts from beta >= 1e6 after a refill LOSE (the sparse
construction cannot recover); each restart from beta 3e4 still gained ~2e-5 when stopped.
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

from medha.discovery.problems.second_autocorrelation import ratio  # noqa: E402


def load_heights(path: str) -> np.ndarray:
    d = json.loads(Path(path).read_text())
    if isinstance(d, dict):
        d = d.get("heights", d.get("sequence"))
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


def fg(x, beta, C):
    """F (to minimise), its gradient in x, and the true Q of a = x^2."""
    n = len(x)
    a = x * x
    c = np.maximum(C.conv(a), 0.0)
    S = c.sum()
    u = c / S
    N = 2 * (u @ u) + u[:-1] @ u[1:]
    r = 2 * n * u
    m = r.max()
    e = np.exp(beta * (r - m))
    Z = e.sum()
    L = m + math.log(Z) / beta
    w = e / Z
    # dN/dc and dL/dc (u = c / S, S = sum c)
    du = 4 * u
    du[1:] += u[:-1]
    du[:-1] += u[1:]
    dN = (du - 2 * N) / S
    dL = 2 * n * (w - (w @ u)) / S
    G = dL / L - dN / N
    ga = 2 * C.corr(G, a)
    q = N / (3 * m / (2 * n))
    return math.log(L) - math.log(N), ga * 2 * x, q


def lbfgs(x, beta, C, iters, deadline, mem=30):
    f, g, q = fg(x, beta, C)
    S, Y = [], []
    best_q, best_x = q, x.copy()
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
            fn, gn, qn = fg(xn, beta, C)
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
        if qn > best_q:
            best_q, best_x = qn, x.copy()
    return x, best_x, best_q


def run(a0, n, seconds, betas, iters, seed, fill, cycles, kick, cbeta, log=print):
    rng = np.random.default_rng(seed)
    a = np.asarray(a0, float)
    if n != len(a):
        if n % len(a):
            raise ValueError("--n must be a multiple of the starting length")
        a = np.repeat(a, n // len(a))
    n = len(a)
    a = a / a.mean()
    C = Conv(n)
    t0 = time.time()
    deadline = t0 + seconds
    best_x = np.sqrt(a)
    best_q = ratio(a)
    log(f"start n={n} Q={best_q:.8f}")
    if fill > 0:
        z = a < fill
        a[z] = fill * (0.5 + rng.random(z.sum()))
    x = np.sqrt(a)
    for beta in betas:
        x, bx, bq = lbfgs(x, beta, C, iters, deadline)
        q = ratio(bx * bx)
        log(f"  beta={beta:10.0f} Q_best={q:.8f} t={time.time() - t0:.0f}s")
        if q > best_q:
            best_q, best_x = q, bx.copy()
        if time.time() > deadline:
            break
    for cyc in range(cycles):
        if time.time() > deadline:
            break
        a = best_x * best_x
        a = a / a.mean()
        z = a < fill
        a[z] = fill * (0.5 + rng.random(z.sum()))
        a = a * np.exp(kick * rng.standard_normal(n))
        x = np.sqrt(a)
        bx = x
        for beta in betas[betas >= cbeta]:
            x, bx, _ = lbfgs(x, beta, C, iters, deadline)
        q = ratio(bx * bx)
        log(f" cycle {cyc} Q={q:.8f} best={max(q, best_q):.8f} t={time.time() - t0:.0f}s")
        if q > best_q:
            best_q, best_x = q, bx.copy()
    return best_x * best_x, best_q


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--init", default=None)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--bmin", type=float, default=3e2)
    ap.add_argument("--bmax", type=float, default=1e8)
    ap.add_argument("--nb", type=int, default=16)
    ap.add_argument("--fill", type=float, default=0.02)
    ap.add_argument("--cycles", type=int, default=0)
    ap.add_argument("--kick", type=float, default=0.0)
    ap.add_argument("--cbeta", type=float, default=3e3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--crop", action="store_true", help="strip the zero heights at both ends of --init first")
    ap.add_argument("--mult", type=int, default=0, help="repeat every height this many times (overrides --n)")
    ap.add_argument("--out", required=True)
    A = ap.parse_args()
    rng = np.random.default_rng(A.seed)
    a0 = load_heights(A.init) if A.init else rng.uniform(0.2, 1.0, A.n)
    if A.crop:                                   # leading and trailing zeros do not change Q (translation invariance)
        nz = np.flatnonzero(a0 > 0)
        a0 = a0[nz[0]: nz[-1] + 1]
        print(f"cropped to the support: {len(a0)} steps", flush=True)
    if A.mult:
        A.n = A.mult * len(a0)
    betas = np.geomspace(A.bmin, A.bmax, A.nb)
    a, q = run(a0, A.n, A.seconds, betas, A.iters, A.seed, A.fill, A.cycles, A.kick, A.cbeta,
               log=lambda s: print(s, flush=True))
    a = a / a.max()
    Path(A.out).write_text(json.dumps({"problem": "6.3", "heights": a.tolist(), "score_float": ratio(a),
                                       "method": "lbfgs_6_3 " + str(vars(A))}))
    print(f"final n={len(a)} Q={ratio(a):.9f} (float; certify with verify_6_3.py)", flush=True)


if __name__ == "__main__":
    main()
