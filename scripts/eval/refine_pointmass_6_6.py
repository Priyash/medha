"""Problem 6.6: free-height refinement of a fitted "pointmass" construction (scripts/eval/fit_pointmass_6_6.py) with the
L-BFGS routine of scripts/eval/lbfgs_6_6.py, started gently (no low-sharpness stage, small refill and kicks), so the
fitted structure (one point-mass cell plus a monotone density) is kept as the start.

    python scripts/eval/refine_pointmass_6_6.py --fit results/pointmass66/fit_pointmass_summary.json --variant pointmass \
        --m 10000 --minutes 10 --out results/pointmass66/refined_m10000.json

The construction is regenerated from the fitted parameters at resolution m (the family's heights are exact cell
averages, so any m that is a multiple of 4 works), trailing zeros are dropped, and the problem's MAX_STEPS = 20000 is
checked: the support is about 1.001-1.003, so the largest usable m is a little below 20000 (--m 0 picks it).
lbfgs_6_6's lags and gradient are replaced by FFT versions (same quantities; float search only), every round's best is
tracked by the hard minimum over the lags, and the result is re-scored by the problem's exact rational scorer.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from medha.discovery.problems import get  # noqa: E402
from medha.discovery.problems.min_autocorrelation import MAX_STEPS  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "eval" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


LB = _load("lbfgs_6_6")
FIT = _load("fit_pointmass_6_6")
BASE = get("6.6")


def _rfft_size(n):
    return 1 << (2 * n - 1).bit_length()


def lags_fft(a, m):
    return FIT.lags(np.asarray(a, float), m)


def fg_fft(x, m, beta):
    """lbfgs_6_6.fg with FFT correlations: minus the soft minimum of r_k = c_k m / S^2 (a = x^2), its gradient, the hard min."""
    a = x * x
    s = a.sum()
    n = len(a)
    c = lags_fft(a, m)
    r = c * m / s ** 2
    lo = r.min()
    e = np.exp(-beta * (r - lo))
    z = e.sum()
    w = e / z
    soft = lo - math.log(z) / beta
    wk = np.zeros(n)
    wk[: min(n, m + 1)] = w[: min(n, m + 1)]
    size = _rfft_size(n)
    fa, fw = np.fft.rfft(a, size), np.fft.rfft(wk, size)
    fwd = np.fft.irfft(fa * np.conj(fw), size)[:n]          # sum_k w_k a_{j+k}
    bwd = np.fft.irfft(fa * fw, size)[:n]                   # sum_k w_k a_{j-k}
    ga = (m / s ** 2) * (fwd + bwd) - 2 * (w @ r) / s
    return -soft, -ga * 2 * x, lo


LB.lags = lags_fft                                          # lbfgs_6_6.ratio and lbfgs use these module globals
LB.fg = fg_fft


def refine(a0, m, seconds, seed=0, fill=1e-4, kick=0.002, betas=(1e3, 3e6, 10), log=print):
    """lbfgs_6_6.run without its low-sharpness first stage: every round refills (gently), kicks (after the first
    round) and runs L-BFGS through the sharpness schedule; the best by the hard minimum is kept (never below the start)."""
    rng = np.random.default_rng(seed)
    deadline = time.time() + seconds
    best = np.asarray(a0, float).copy()
    best_r = LB.ratio(best, m)
    log(f"  start R={best_r:.12f}")
    sched = np.geomspace(betas[0], betas[1], int(betas[2]))
    rounds = 0
    while time.time() < deadline:
        a = best / best.mean()
        z = a < fill
        a[z] = fill * (0.5 + rng.random(z.sum()))
        if rounds:
            a *= np.exp(kick * rng.standard_normal(len(a)))
        x = np.sqrt(a)
        for beta in sched:
            x, r = LB.lbfgs(x, m, beta, 300, deadline)
            if r > best_r:
                best, best_r = x * x, r
                log(f"  round {rounds} beta {beta:.1e}: R={best_r:.12f}")
            if time.time() > deadline:
                break
        rounds += 1
    return best, best_r


def heights_at(variant, deg, params, m):
    ns = FIT.namespace(variant, deg)
    h = FIT.Fitter(ns, m).h(np.asarray(params, float))
    nz = np.flatnonzero(h > 0)
    return h[: nz[-1] + 1]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fit", required=True, help="a fit summary JSON (fit_pointmass_6_6.py), a fitted construction JSON "
                    "(with params), or a refined construction JSON (heights only: continued at its own m)")
    ap.add_argument("--variant", default="pointmass")
    ap.add_argument("--deg", type=int, default=10)
    ap.add_argument("--m", type=int, default=10000, help="steps per unit; 0: the largest multiple of 4 that fits MAX_STEPS")
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--fill", type=float, default=1e-4)
    ap.add_argument("--kick", type=float, default=0.002)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--betas", type=float, nargs=3, default=[1e3, 3e6, 10], help="sharpness schedule: lo hi count")
    ap.add_argument("--out", required=True)
    A = ap.parse_args()
    d = json.loads(Path(A.fit).read_text())
    params = None
    if "per_m" in d:                                       # a summary: the best fit over its resolutions
        best_m = max(d["per_m"], key=lambda k: d["per_m"][k]["exact"])
        params = d["per_m"][best_m]["params"]
    elif "params" in d:
        params = d["params"]
    m = A.m if params is not None else int(d["steps_per_unit"])
    if params is None:
        a0 = np.asarray(d["heights"], float)
    elif m == 0:
        m = 4 * (MAX_STEPS // 4)
        while len(heights_at(A.variant, A.deg, params, m)) > MAX_STEPS:
            m -= 4
    if params is not None:
        a0 = heights_at(A.variant, A.deg, params, m)
    assert len(a0) <= MAX_STEPS, f"{len(a0)} steps > MAX_STEPS = {MAX_STEPS}: use a smaller m"
    print(f"m={m} n={len(a0)} support={len(a0) / m:.5f}", flush=True)
    a, r = refine(a0, m, 60 * A.minutes, A.seed, A.fill, A.kick, betas=tuple(A.betas),
                  log=lambda s: print(s, flush=True))
    a = a / a.max()
    start = BASE.evaluate({"steps_per_unit": m, "heights": (a0 / a0.max()).tolist()}).value
    exact = BASE.evaluate({"steps_per_unit": m, "heights": a.tolist()})
    assert exact.valid, exact
    Path(A.out).write_text(json.dumps({"problem": "6.6", "steps_per_unit": m, "heights": a.tolist(), "score": exact.value,
                                       "start_score": start, "method": "refine_pointmass_6_6 " + str(vars(A))}))
    print(f"final m={m} n={len(a)} start {start:.12f} -> R={exact.value:.12f} (exact)", flush=True)


if __name__ == "__main__":
    main()
