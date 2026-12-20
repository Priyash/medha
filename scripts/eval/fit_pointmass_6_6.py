"""Problem 6.6: fit the "pointmass" structured family of 6.6s (a point mass at 0 plus a nondecreasing degree-10 Bernstein
density on [b, L]; medha/discovery/problems/min_autocorrelation_family.py) classically, no model calls.

    python scripts/eval/fit_pointmass_6_6.py --variant pointmass --ms 2000 5000 10000 --out results/pointmass66

1. multi-start: the fixed structured engine (search() of the composed seed program) from init_params(rng), seeds
   0..S-1, at a coarse resolution (n = 1.25 * --coarse-m steps);
2. minimax polish: the epigraph problem max z s.t. r_k(theta) >= z over the lags k within a window of the minimum, by
   SLSQP (quasi-Newton, so it handles the curvature that makes plain sequential LP crawl: measured 19 Dec 2026, SLP
   gained 5e-5 in 60 steps where SLSQP reached the optimum, 1e-4 higher, in 15 s), rounds re-select the lags and widen
   the window when a round fails; a round is kept only if the exact minimum over ALL lags rises (float, FFT lags).
   Gradients by central differences of the family. (Fitter.slp, a trust-region sequential LP, is kept as a fallback);
3. continuation in m: the parameters do not depend on the resolution, so the best fit at one m starts the next.
Every saved construction is re-scored by the problem's exact rational scorer (medha/discovery/problems/min_autocorrelation.py).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog, minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from medha.discovery.problems import get  # noqa: E402

P = get("6.6s")
BASE = get("6.6")


def namespace(variant: str, deg: int = 10) -> dict:
    """The composed 6.6s program of a seed variant (deg: the polynomial degree, DEG = 10 in the variant)."""
    src = P.seed_family(variant).replace("DEG = 10\n", f"DEG = {deg}\n", 1)
    ns = {"__name__": "candidate"}
    exec(compile(P.compose(src), "<pointmass>", "exec"), ns)
    return ns


def lags(h: np.ndarray, m: int) -> np.ndarray:
    """c_k = sum_i h_i h_{i+k}, k = 0..m, by FFT (floats; the exact scorer certifies)."""
    n = len(h)
    size = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(h, size)
    c = np.fft.irfft(spec * np.conj(spec), size)[:n]
    return c[: m + 1] if m < n else np.concatenate([c, np.zeros(m + 1 - n)])


def rvec(h: np.ndarray, m: int) -> np.ndarray:
    return m * lags(h, m) / np.abs(h).sum() ** 2


class Fitter:
    def __init__(self, ns: dict, m: int):
        self.ns, self.m = ns, m
        self.n = int(round(1.25 * m))
        assert abs(self.n / 1.25 - m) < 1e-9, "1.25 m must be an integer (m a multiple of 4)"

    def h(self, theta):
        return np.asarray(self.ns["family"](np.asarray(theta, float).copy(), self.n), float)

    def r(self, theta):
        with np.errstate(all="ignore"):
            v = rvec(self.h(theta), self.m)
        return v if np.all(np.isfinite(v)) else None

    def value(self, theta):
        v = self.r(theta)
        return -math.inf if v is None else float(v.min())

    def jac(self, theta, eps=1e-6):
        cols = []
        for i in range(len(theta)):
            e = eps * max(1.0, abs(theta[i]))
            tp, tm = theta.copy(), theta.copy()
            tp[i] += e
            tm[i] -= e
            cols.append((self.r(tp) - self.r(tm)) / (2 * e))
        return np.stack(cols, axis=1)

    def polish(self, theta, win=2e-3, rounds=8, log=None, deadline=math.inf):
        """SLSQP on the epigraph form over the near-active lags (see the module docstring)."""
        theta = np.asarray(theta, float).copy()
        k = len(theta)
        for rd in range(rounds):
            if time.time() > deadline:
                break
            r = self.r(theta)
            cur = float(r.min())
            sel = np.flatnonzero(r[1:] <= cur + win) + 1

            def cons(x, sel=sel):
                v = self.r(x[:k])
                return (v[sel] if v is not None else np.full(len(sel), -1.0)) - x[k]

            def cons_jac(x, sel=sel):
                return np.hstack([self.jac(x[:k])[sel], -np.ones((len(sel), 1))])

            try:
                res = minimize(lambda x: -x[k], np.r_[theta, cur], jac=lambda x: np.r_[np.zeros(k), -1.0],
                               constraints=[{"type": "ineq", "fun": cons, "jac": cons_jac}], method="SLSQP",
                               options={"maxiter": 400, "ftol": 1e-15})
                cand = res.x[:k]
                vc = self.value(cand)
            except Exception as e:                              # a failed round (e.g. the family overflowing at a trial point)
                if log:
                    log(f"    polish round {rd} failed: {type(e).__name__}: {e}")
                vc = -math.inf
            if log:
                log(f"    polish round {rd}: {len(sel)} lags, R={max(vc, cur):.12f}")
            if vc > cur + 1e-14:
                theta = cand
            else:
                win *= 3
                if rd >= 3:
                    break
        return theta, self.value(theta)

    def slp(self, theta, iters=200, delta=0.05, log=None, deadline=math.inf):
        theta = np.asarray(theta, float).copy()
        r = self.r(theta)
        cur = float(r.min())
        k = len(theta)
        for it in range(iters):
            if delta < 1e-11 or time.time() > deadline:
                break
            J = self.jac(theta)
            reach = np.abs(J).sum(axis=1) * delta
            sel = np.flatnonzero(r - reach <= cur + reach.max())
            sel = sel[sel >= 1]                                 # lag 0 never binds (it holds the point mass squared)
            A = np.hstack([-J[sel], np.ones((len(sel), 1))])    # z - J dtheta <= r
            res = linprog(np.r_[np.zeros(k), -1.0], A_ub=A, b_ub=r[sel],
                          bounds=[(-delta, delta)] * k + [(None, None)], method="highs")
            if res.status != 0:
                delta *= 0.3
                continue
            cand = theta + res.x[:k]
            rc = self.r(cand)
            vc = -math.inf if rc is None else float(rc.min())
            if vc > cur:
                theta, r, cur = cand, rc, vc
                delta = min(delta * 1.6, 0.5)
            else:
                delta *= 0.3
            if log and it % 10 == 0:
                log(f"    slp it {it}: R={cur:.12f} delta={delta:.1e} active-set {len(sel)}")
        return theta, cur


def save(ns, theta, m, path: Path, meta: dict) -> float:
    f = Fitter(ns, m)
    h = f.h(theta)
    nz = np.flatnonzero(h > 0)
    h = h[: nz[-1] + 1]                                        # trailing zeros do not change R
    h = h / h.max()
    cons = {"steps_per_unit": m, "heights": h.tolist()}
    s = BASE.evaluate(cons)                                     # the exact rational scorer
    assert s.valid, s
    path.write_text(json.dumps({"problem": "6.6", **cons, "score": s.value, "params": [float(x) for x in theta],
                                **meta}))
    return s.value


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variant", default="pointmass")
    ap.add_argument("--deg", type=int, default=10, help="the polynomial degree (the family's DEG)")
    ap.add_argument("--ms", type=int, nargs="+", default=[2000, 5000, 10000])
    ap.add_argument("--coarse-m", type=int, default=500)
    ap.add_argument("--starts", type=int, default=12, help="engine seeds at the coarse resolution")
    ap.add_argument("--evals", type=int, default=30000, help="engine family-call budget a seed")
    ap.add_argument("--keep", type=int, default=4, help="the best coarse fits polished at the first m")
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--out", default="results/pointmass66")
    A = ap.parse_args()
    t0 = time.time()
    deadline = t0 + 60 * A.minutes
    out = Path(A.out)
    out.mkdir(parents=True, exist_ok=True)
    ns = namespace(A.variant, A.deg)
    tag = A.variant + (f"_deg{A.deg}" if A.deg != 10 else "")

    def log(s):
        print(f"[{time.time() - t0:7.1f}s] {s}", flush=True)

    coarse = Fitter(ns, A.coarse_m)
    fits = []
    for seed in range(A.starts):
        res = ns["search"]({"n": coarse.n, "evals": A.evals}, 120.0, seed)
        theta = np.asarray(res["params"], float)
        fits.append((coarse.value(theta), seed, theta))
        log(f"engine seed {seed} m={A.coarse_m}: R={fits[-1][0]:.9f}")
    fits.sort(key=lambda x: -x[0])
    summary = {"variant": A.variant, "deg": A.deg, "coarse_m": A.coarse_m, "engine": [(s, v) for v, s, _ in fits], "per_m": {}}
    cands = [(v, s, th) for v, s, th in fits[: A.keep]]
    for mi, m in enumerate(A.ms):
        f = Fitter(ns, m)
        polished = []
        for v0, seed, th in cands:
            th2, v = f.polish(th, deadline=deadline, log=log)
            log(f"m={m} start seed {seed}: {f.value(th):.12f} -> polished {v:.12f}")
            polished.append((v, seed, th2))
        polished.sort(key=lambda x: -x[0])
        v, seed, th = polished[0]
        exact = save(ns, th, m, out / f"fit_{tag}_m{m}.json",
                     {"method": f"fit_pointmass_6_6 variant={A.variant} deg={A.deg} seed={seed} m={m}"})
        log(f"m={m} BEST seed {seed}: float {v:.12f}, exact {exact:.12f}")
        summary["per_m"][m] = {"exact": exact, "float": v, "seed": seed, "params": [float(x) for x in th],
                               "all": [(s, vv) for vv, s, _ in polished]}
        cands = polished[:1] if mi + 1 < len(A.ms) else cands
        (out / f"fit_{tag}_summary.json").write_text(json.dumps(summary, indent=1))
        if time.time() > deadline:
            log("time budget reached")
            break


if __name__ == "__main__":
    main()
