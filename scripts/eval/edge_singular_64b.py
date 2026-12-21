"""Problem 6.4(b): edge-singular terms as sub-grid structure for a resolution push (an A/B against plain --mult).

    python scripts/eval/edge_singular_64b.py --init data/constructions/6.4b_medha_llm32b_s11_n2400.json --mult 2 \
        --out results/push64b-32b/s11_n4800_edge_init.json
    python scripts/eval/lbfgs_6_4.py --variant b --init results/push64b-32b/s11_n4800_edge_init.json --cycles 1000 \
        --bmin 300 --seconds 5400 --out results/push64b-32b/s11_n4800_edge.json

Why: our best constructions' largest heights sit in the outermost cells (x = +-1/4) and grow with the resolution (29.5
at n = 1200, 41.8 at n = 2400), as for a function with integrable endpoint singularities d^(-alpha), d the distance to
the endpoint (alpha = 1/2 is the borderline where f*f stays bounded at t = +-1/2). Equal steps resolve such a function
only to the first cell. Plain --mult repeats every height (the same function on a finer grid), so the optimiser has to
discover the sub-grid shape of the spike itself.

Method: start = repeat(base, mult) + sum over the two ends of a_e * (S_n(alpha_e) - repeat(S_n0(alpha_e), mult)), where
S_m(alpha) is the exact cell average of d^(-alpha) on m equal cells. The correction has zero mean in every coarse cell,
so the coarse-cell averages (and sum a) are unchanged and a_e = 0 gives exactly the plain --mult start. The 4
parameters (a_L, alpha_L, a_R, alpha_R) are fitted by Nelder-Mead on the float R_b; the start is written for
lbfgs_6_4.py (--mult 1). Also printed: each end's apparent exponent from a log-log fit of the outer base heights.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def load_heights(path):
    d = json.loads(Path(path).read_text())
    if isinstance(d, dict):
        d = d.get("heights", d.get("construction"))
    return np.asarray(d, dtype=np.float64)


def r_b(a):
    return float(2 * a.size * np.convolve(a, a).max() / a.sum() ** 2)


def cell_avg_left(m, alpha):
    """Exact average of u^(-alpha) over [i/m, (i+1)/m], i = 0..m-1 (u in (0, 1): the whole support), alpha < 1."""
    i = np.arange(m + 1, dtype=np.float64)
    p = i ** (1.0 - alpha)
    return m ** alpha * np.diff(p) / (1.0 - alpha)


def correction(n0, mult, alpha):
    """Sub-grid part of the left-end singular term: fine cell averages minus their coarse-cell averages."""
    fine = cell_avg_left(n0 * mult, alpha)
    coarse = cell_avg_left(n0, alpha)
    return fine - np.repeat(coarse, mult)


def apparent_exponent(h, k=8):
    """Slope of log|h_i| against log(i + 1/2) over the k outermost cells (from the left end)."""
    x = np.log(np.arange(k) + 0.5)
    y = np.log(np.abs(h[:k]) + 1e-300)
    return float(-np.polyfit(x, y, 1)[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", required=True)
    ap.add_argument("--mult", type=int, default=2)
    ap.add_argument("--starts", type=int, default=12, help="Nelder-Mead restarts over the exponents")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=0.0,
                    help="skip the fit: fixed exponent at both ends, a_e = h_e / (2 sqrt n0) (alpha = 1/2: the outer "
                         "coarse cell splits as the singularity predicts, h_e (sqrt 2, 2 - sqrt 2) for mult 2); the "
                         "start for a joint re-fit by lbfgs_6_4.py")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    base = load_heights(a.init)
    base = base / np.abs(base).max()
    n0, mult = base.size, a.mult
    up = np.repeat(base, mult)
    r_plain = r_b(up)
    print(f"base n={n0}: R_b={r_b(base):.10f}; plain --mult {mult} (n={n0 * mult}): R_b={r_plain:.10f}")
    print(f"apparent edge exponents of the base (8 outer cells): left {apparent_exponent(base):.3f}, "
          f"right {apparent_exponent(base[::-1]):.3f}; outer heights left {base[:3].round(3)}, right {base[-3:].round(3)}")

    def build(p):
        aL, alL, aR, alR = p
        if not (0.0 < alL < 0.99 and 0.0 < alR < 0.99):
            return None
        return up + aL * correction(n0, mult, alL) + aR * correction(n0, mult, alR)[::-1]

    def obj(p):
        h = build(p)
        if h is None:
            return 10.0
        v = r_b(h)
        return v if math.isfinite(v) else 10.0

    if a.alpha > 0:
        # a_e * (coarse cell-average of d^(-alpha) in the outer cell) = h_e: the singular term carries the edge height
        c0 = cell_avg_left(n0, a.alpha)[0]
        p = np.array([base[0] / c0, a.alpha, base[-1] / c0, a.alpha])
        h = build(p)
        v = r_b(h)
        print(f"fixed alpha={a.alpha}: R_b={v:.10f} (plain {r_plain:.10f}; {v - r_plain:+.3e}); outer fine cells "
              f"left {h[:mult].round(4)}, right {h[-mult:].round(4)}")
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"heights": [float(x) for x in h], "n": int(h.size), "R_b_float": v,
                                           "R_b_plain_mult": r_plain, "params": [float(x) for x in p],
                                           "init": a.init, "mult": mult}))
        print(f"wrote {a.out}")
        return

    rng = np.random.default_rng(a.seed)
    best_v, best_p = r_plain, np.array([0.0, 0.5, 0.0, 0.5])
    # the edge heights set the scale of a_e (heights are normalised to max |h| = 1)
    for s in range(a.starts):
        p0 = np.array([rng.normal(0, 0.05), rng.uniform(0.2, 0.8), rng.normal(0, 0.05), rng.uniform(0.2, 0.8)])
        if s == 0:
            p0 = np.array([0.0, 0.5, 0.0, 0.5])
        res = minimize(obj, p0, method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-12, "maxiter": 4000})
        print(f"  start {s:2d}: R_b={res.fun:.10f} params={np.round(res.x, 5).tolist()}")
        if res.fun < best_v:
            best_v, best_p = float(res.fun), res.x
    h = build(best_p)
    gain = r_plain - best_v
    print(f"edge-singular start: R_b={best_v:.10f} (plain {r_plain:.10f}; gain {gain:.3e}) params "
          f"aL={best_p[0]:.5f} alphaL={best_p[1]:.4f} aR={best_p[2]:.5f} alphaR={best_p[3]:.4f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"heights": [float(x) for x in h], "n": int(h.size), "R_b_float": best_v,
                                       "R_b_plain_mult": r_plain, "params": [float(x) for x in best_p],
                                       "init": a.init, "mult": mult}))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
