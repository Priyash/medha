"""Problem 6.5 (Erdős minimum overlap, upper bound): L-BFGS on a smoothed maximum with continuation, then exact
certification. No LLM.

    python scripts/eval/opt_6_5.py --seconds 480 --out /tmp/e.json                      # from scratch
    python scripts/eval/opt_6_5.py --init data/constructions/discover/results/mathematics/ttt_erdos_sequence.json \
        --seconds 600 --out /tmp/e_ttt.json                                                 # from TTT-Discover's 600 steps

Method (the recipe that worked on 6.2/6.6, scripts/eval/lbfgs_6_2.py):
- f = sigmoid(z - tau) on n equal steps, tau solved so that mean f = 1/2 (int f = 1): f stays in [0, 1] and the
  normalisation is exact by construction, so L-BFGS runs unconstrained in z.
- Objective: log-sum-exp_beta of the 2n-1 lag overlaps M_k = (2/n) sum_i f_i (1 - f_{i+k}), with an FFT gradient; beta
  rises geometrically (continuation) from 1e2 to 1e8.
- From scratch: several random starts at small n, keep the best, then double n (np.repeat leaves the score unchanged)
  and re-optimise, with gentle restart cycles (a small kick in z, rerun from a mid beta, keep if better).
- The result is rounded to integer heights a_i / D with sum a = n D / 2 exactly and certified with
  medha.discovery.problems.erdos_overlap.certify (exact integers); the JSON is written only with the exact bound.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from medha.discovery.problems.erdos_overlap import certify, overlap  # noqa: E402


def conv(a, b):
    n = len(a) + len(b) - 1
    if min(len(a), len(b)) <= 512:
        return np.convolve(a, b)
    size = 1 << (n - 1).bit_length()
    return np.fft.irfft(np.fft.rfft(a, size) * np.fft.rfft(b, size), size)[:n]


def heights(z):
    """f = sigmoid(z - tau) with mean exactly 1/2 (Newton on tau, safeguarded by bisection)."""
    lo, hi = z.min() - 40, z.max() + 40
    tau = float(np.median(z))
    for _ in range(100):
        h = 0.5 * (1 + np.tanh(0.5 * (z - tau)))
        r = h.mean() - 0.5
        if abs(r) < 1e-15:
            break
        if r > 0:
            lo = tau
        else:
            hi = tau
        s = (h * (1 - h)).mean()
        step = r / s if s > 0 else 0.0
        tau = tau + step
        if not lo < tau < hi:
            tau = 0.5 * (lo + hi)
    return h


def fg(z, beta):
    n = len(z)
    h = heights(z)
    g = 1 - h
    M = conv(g, h[::-1]) * (2.0 / n)            # M[k + n - 1] = (2/n) sum_i h_i g_{i+k}
    m = M.max()
    e = np.exp(beta * (M - m))
    Z = e.sum()
    F = m + np.log(Z) / beta
    W = e / Z
    term1 = conv(g, W[::-1])[n - 1: 2 * n - 1]             # sum_k w_k g_{j+k}
    term2 = conv(h, W)[n - 1: 2 * n - 1]                   # sum_k w_k h_{j-k}
    gh = (2.0 / n) * (term1 - term2)
    s = h * (1 - h)
    S = s.sum()
    gz = s * (gh - (s @ gh) / S) if S > 0 else np.zeros(n)
    return F, gz, m


def lbfgs(z, beta, iters, mem=30, deadline=None):
    f, g, mx = fg(z, beta)
    S, Y = [], []
    best_m, best_z = mx, z.copy()
    for _ in range(iters):
        if deadline and time.time() > deadline:
            break
        q = g.copy()
        al = []
        for s, y in reversed(list(zip(S, Y))):
            rho = 1 / (y @ s)
            a_ = rho * (s @ q)
            al.append((a_, rho, s, y))
            q -= a_ * y
        if S:
            q *= (S[-1] @ Y[-1]) / (Y[-1] @ Y[-1])
        else:
            q *= 1e-1 / max(1e-30, np.abs(g).max())
        for a_, rho, s, y in reversed(al):
            q += s * (a_ - rho * (y @ q))
        d = -q
        gd = g @ d
        if gd >= 0:
            S, Y = [], []
            d = -g * 1e-1 / max(1e-30, np.abs(g).max())
            gd = g @ d
        t, ok = 1.0, False
        for _ in range(40):
            zn = np.clip(z + t * d, -60, 60)
            fn, gn, mn = fg(zn, beta)
            if fn <= f + 1e-4 * t * gd:
                ok = True
                break
            t *= 0.5
        if not ok:
            if not S:
                break
            S, Y = [], []
            continue
        s, y = zn - z, gn - g
        if s @ y > 1e-12 * np.sqrt((s @ s) * (y @ y)):
            S.append(s)
            Y.append(y)
            if len(S) > mem:
                S.pop(0)
                Y.pop(0)
        z, f, g = zn, fn, gn
        if mn < best_m:
            best_m, best_z = mn, z.copy()
    return z, best_z, best_m


def score(z):
    return overlap(heights(z))


def anneal(z, betas, iters, deadline):
    best_z, best = z.copy(), score(z)
    for beta in betas:
        z, bz, _ = lbfgs(z, beta, iters, deadline=deadline)
        v = score(bz)
        if v < best:
            best, best_z = v, bz.copy()
        if time.time() > deadline:
            break
    return best_z, best


def to_z(h):
    h = np.clip(np.asarray(h, float), 1e-12, 1 - 1e-12)
    return np.log(h) - np.log1p(-h)


def integerise(h, bits=40):
    """Integer heights a with 0 <= a <= D and sum a = n D / 2 exactly (n * max a <= 2 sum a: admissible)."""
    n, D = len(h), 1 << bits
    a = np.clip(np.rint(np.asarray(h) * D), 0, D).astype(object)
    a = [int(x) for x in a]
    diff = n * D // 2 - sum(a)
    order = np.argsort(-np.abs(np.asarray(h) - 0.5))[::-1]      # most interior heights first
    i = 0
    while diff != 0:
        j = int(order[i % n])
        step = 1 if diff > 0 else -1
        if 0 <= a[j] + step <= D:
            a[j] += step
            diff -= step
        i += 1
    return a, D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="", help="a JSON list, or a dict with 'sequence' or 'heights'")
    ap.add_argument("--seconds", type=float, default=300)
    ap.add_argument("--n0", type=int, default=50, help="from scratch: starting number of steps")
    ap.add_argument("--starts", type=int, default=12, help="from scratch: random starts at n0")
    ap.add_argument("--nmax", type=int, default=1600)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--bmin", type=float, default=1e2)
    ap.add_argument("--bmax", type=float, default=1e8)
    ap.add_argument("--nb", type=int, default=13)
    ap.add_argument("--cycles", type=int, default=1000)
    ap.add_argument("--kick", type=float, default=0.05)
    ap.add_argument("--cbeta", type=float, default=1e4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    A = ap.parse_args()
    rng = np.random.default_rng(A.seed)
    betas = np.geomspace(A.bmin, A.bmax, A.nb)
    t0 = time.time()
    deadline = t0 + A.seconds
    log = lambda m: print(f"[{time.time() - t0:6.1f}s] {m}", flush=True)   # noqa: E731

    if A.init:
        d = json.load(open(A.init))
        p = np.asarray(d if isinstance(d, list) else d.get("sequence", d.get("heights")), float)
        h = p * len(p) / (2 * p.sum())
        z = to_z(h)
        best = score(z)
        log(f"init n={len(z)} M={best:.10f}")
        # the published function first gets polished at its own n (its tiny heights refilled a little)
        z, best = anneal(z, betas[betas >= A.cbeta], A.iters, min(deadline, t0 + A.seconds * 0.25))
        log(f"polished at n={len(z)}: M={best:.10f}")
    else:
        best, z = np.inf, None
        per = A.seconds * 0.2 / A.starts
        for k in range(A.starts):
            z0 = rng.normal(0, 1.0, A.n0)
            zk, v = anneal(z0, betas, A.iters, min(deadline, time.time() + per))
            log(f"start {k}: n={A.n0} M={v:.10f}")
            if v < best:
                best, z = v, zk
    # continuation in n with restart cycles; time split evenly over the doublings
    levels = [len(z)]
    while levels[-1] * 2 <= A.nmax:
        levels.append(levels[-1] * 2)
    for li, n in enumerate(levels):
        if n != len(z):
            z = np.repeat(z, n // len(z))
        level_end = time.time() + (deadline - time.time()) / (len(levels) - li)
        z, v = anneal(z, betas[betas >= A.cbeta], A.iters, level_end)
        cyc = 0
        while time.time() < level_end and cyc < A.cycles:
            zk = z + A.kick * rng.standard_normal(n)
            zk, vk = anneal(zk, betas[betas >= A.cbeta], A.iters, level_end)
            if vk < v:
                z, v = zk, vk
            cyc += 1
        log(f"n={n}: M={v:.10f} after {cyc} restart cycles")
    h = heights(z)
    a, D = integerise(h)
    exact = certify(a)
    log(f"certified n={len(a)}: M = {float(exact):.12f} exactly ({exact.numerator}/{exact.denominator})")
    json.dump({"problem": "6.5", "n": len(a), "den": D, "heights": a,
               "bound": f"{exact.numerator}/{exact.denominator}", "bound_float": float(exact),
               "method": "scripts/eval/opt_6_5.py " + " ".join(sys.argv[1:]), "seconds": round(time.time() - t0, 1)},
              open(A.out, "w"))
    log(f"wrote {A.out}")


if __name__ == "__main__":
    main()
