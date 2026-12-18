"""Problem 6.50 (max/min distance ratio, upper bound on C(d, n)^2): multi-start L-BFGS on a smoothed log-ratio with
continuation, an active-set Gauss-Newton polish, then exact certification. No LLM.

    python scripts/eval/opt_6_50.py --d 2 --n 16 --seconds 300 --out /tmp/r2.json
    python scripts/eval/opt_6_50.py --d 3 --n 14 --seconds 150 --out /tmp/r3.json

Method (the 6.2/6.6 recipe, scripts/eval/lbfgs_6_2.py, adapted to points):
- Objective: lse_beta(log D_ij) + lse_beta(-log D_ij) over all pairs, D = squared distance: a smooth upper bound on
  log(max D / min D), scale-free; beta rises geometrically (continuation) from 3 to 1e8.
- Many random starts (uniform in a cube), each annealed in beta; the best few get gentle restarts (small kicks).
- Polish: the pairs within 1e-6 of the max or of the min are made exactly equal (D = 1 for the min set, D = M for the
  max set) by Gauss-Newton with minimum-norm steps; kept only if the exact ratio improves.
- The points (floats, i.e. dyadic rationals) are certified with medha.discovery.problems.max_min_ratio.certify, exactly.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from medha.discovery.problems.max_min_ratio import certify  # noqa: E402


class Obj:
    def __init__(self, n, d):
        self.n, self.d = n, d
        self.I, self.J = np.triu_indices(n, 1)

    def ratio(self, x):
        X = x.reshape(self.n, self.d)
        D = ((X[self.I] - X[self.J]) ** 2).sum(1)
        return D.max() / D.min()

    def fg(self, x, beta):
        X = x.reshape(self.n, self.d)
        diff = X[self.I] - X[self.J]
        D = (diff ** 2).sum(1)
        if D.min() <= 0:
            return np.inf, np.zeros_like(x), np.inf
        L = np.log(D)
        m1, m2 = L.max(), (-L).max()
        e1, e2 = np.exp(beta * (L - m1)), np.exp(beta * (-L - m2))
        F = m1 + np.log(e1.sum()) / beta + m2 + np.log(e2.sum()) / beta
        dL = e1 / e1.sum() - e2 / e2.sum()
        coef = (dL / D)[:, None] * 2 * diff
        G = np.zeros_like(X)
        np.add.at(G, self.I, coef)
        np.add.at(G, self.J, -coef)
        return F, G.ravel(), m1 + m2


def lbfgs(obj, x, beta, iters, mem=20):
    f, g, _ = obj.fg(x, beta)
    S, Y = [], []
    for _ in range(iters):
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
            q *= 1e-2 / max(1e-30, np.abs(g).max())
        for a_, rho, s, y in reversed(al):
            q += s * (a_ - rho * (y @ q))
        d = -q
        gd = g @ d
        if gd >= 0:
            S, Y = [], []
            d = -g * 1e-2 / max(1e-30, np.abs(g).max())
            gd = g @ d
        t, ok = 1.0, False
        for _ in range(40):
            xn = x + t * d
            fn, gn, _ = obj.fg(xn, beta)
            if fn <= f + 1e-4 * t * gd:
                ok = True
                break
            t *= 0.5
        if not ok:
            if not S:
                break
            S, Y = [], []
            continue
        s, y = xn - x, gn - g
        if abs(f - fn) < 1e-16 * max(1.0, abs(f)):
            x, f, g = xn, fn, gn
            break
        if s @ y > 1e-12 * np.sqrt((s @ s) * (y @ y)):
            S.append(s)
            Y.append(y)
            if len(S) > mem:
                S.pop(0)
                Y.pop(0)
        x, f, g = xn, fn, gn
    return x


def anneal(obj, x, betas, iters):
    for beta in betas:
        x = lbfgs(obj, x, beta, iters)
        X = x.reshape(obj.n, obj.d)
        X = X - X.mean(0)                                  # translation and scale are free: fix them
        x = (X / np.sqrt(((X[obj.I] - X[obj.J]) ** 2).sum(1).min())).ravel()
    return x


def polish(obj, x, tol=1e-6, steps=30):
    """Gauss-Newton on the active set: D = 1 on the near-min pairs, D = M on the near-max pairs (unknowns x and M)."""
    X = x.reshape(obj.n, obj.d).copy()
    D = ((X[obj.I] - X[obj.J]) ** 2).sum(1)
    X /= np.sqrt(D.min())
    D = ((X[obj.I] - X[obj.J]) ** 2).sum(1)
    M = D.max()
    lo = np.flatnonzero(D <= 1 + tol)
    hi = np.flatnonzero(D >= M * (1 - tol))
    act = np.concatenate([lo, hi])
    for _ in range(steps):
        diff = X[obj.I[act]] - X[obj.J[act]]
        D_act = (diff ** 2).sum(1)
        r = D_act - np.concatenate([np.ones(len(lo)), np.full(len(hi), M)])
        Jm = np.zeros((len(act), obj.n * obj.d + 1))
        for row, (i, j) in enumerate(zip(obj.I[act], obj.J[act])):
            Jm[row, i * obj.d:(i + 1) * obj.d] = 2 * diff[row]
            Jm[row, j * obj.d:(j + 1) * obj.d] = -2 * diff[row]
        Jm[len(lo):, -1] = -1.0
        step = np.linalg.lstsq(Jm, -r, rcond=None)[0]
        X = X + step[:-1].reshape(obj.n, obj.d)
        M = M + step[-1]
        if np.abs(r).max() < 1e-15:
            break
    return X.ravel()


def exact_ratio(obj, x):
    return certify(x.reshape(obj.n, obj.d).tolist(), obj.d, obj.n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=2)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--bmin", type=float, default=3.0)
    ap.add_argument("--bmax", type=float, default=1e8)
    ap.add_argument("--nb", type=int, default=15)
    ap.add_argument("--refine", type=float, default=0.3, help="fraction of the time for kicks around the best starts")
    ap.add_argument("--kick", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    A = ap.parse_args()
    rng = np.random.default_rng(A.seed)
    obj = Obj(A.n, A.d)
    betas = np.geomspace(A.bmin, A.bmax, A.nb)
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.1f}s] {m}", flush=True)   # noqa: E731
    pool = []                                   # (float ratio, x)
    starts = 0
    explore_end = t0 + A.seconds * (1 - A.refine)
    while time.time() < explore_end:
        x = anneal(obj, rng.uniform(-1, 1, A.n * A.d), betas, A.iters)
        pool.append((obj.ratio(x), x))
        starts += 1
        if starts % 50 == 0:
            pool.sort(key=lambda p: p[0])
            pool = pool[:20]
            log(f"{starts} starts, best ratio^2 {pool[0][0]:.12f}")
    pool.sort(key=lambda p: p[0])
    pool = pool[:20]
    distinct = len({round(p[0], 7) for p in pool})
    log(f"explore done: {starts} starts, best {pool[0][0]:.12f}; {distinct} distinct values among the top 20")
    # gentle restarts around the top 5 basins
    top = [list(p) for p in pool[:5]]
    k = 0
    while time.time() < t0 + A.seconds:
        b = top[k % len(top)]
        x = anneal(obj, b[1] + A.kick * rng.standard_normal(b[1].shape), betas[betas >= 1e2], A.iters)
        r = obj.ratio(x)
        if r < b[0]:
            b[0], b[1] = r, x
        k += 1
    top.sort(key=lambda p: p[0])
    log(f"after {k} restarts: best {top[0][0]:.12f}")
    best_exact, best_x = None, None
    for r, x in top:
        for cand in (x, polish(obj, x)):
            try:
                e = exact_ratio(obj, cand)
            except ValueError:
                continue
            if best_exact is None or e < best_exact:
                best_exact, best_x = e, cand
    log(f"certified ratio^2 = {float(best_exact):.15f} (exact fraction with a {len(str(best_exact.denominator))}-digit "
        f"denominator)")
    json.dump({"problem": "6.50" if (A.d, A.n) == (2, 16) else f"6.50d{A.d}n{A.n}", "d": A.d, "n": A.n,
               "points": best_x.reshape(A.n, A.d).tolist(),
               "ratio_squared": f"{best_exact.numerator}/{best_exact.denominator}",
               "ratio_squared_float": float(best_exact), "starts": starts,
               "method": "scripts/eval/opt_6_50.py " + " ".join(sys.argv[1:]), "seconds": round(time.time() - t0, 1)},
              open(A.out, "w"))
    log(f"wrote {A.out}")


if __name__ == "__main__":
    main()
