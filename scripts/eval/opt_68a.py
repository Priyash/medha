"""Problem 68a (Korenblum's constant, upper bound; medha/discovery/problems/korenblum.py): a classical optimiser.

    python scripts/eval/opt_68a.py --seconds 1500 --out results/gaps/68a.json

Method (no LLM):
- At a fixed radius c, maximise log Q(f, g) = min over the circles |z| = c, 1 of log(|g|^2 / |f|^2) + log ||f||^2 -
  log ||g||^2 (Q > 1 at c: the pair certifies kappa < c, if g has no zeros in the annulus), via L-BFGS on a
  log-sum-exp soft minimum with continuation in its sharpness (exact gradient by FFT).
- Outer loop over c: the pair's float score c* (korenblum.pair_score) is the truth, so after each fit hi = min(hi, c*),
  and c moves by bisection between the last failure and hi (warm starts).
- Stage 1, the rotational family f = p(z^N), g = z^s q(z^N) (found in exploration): for each N, multi-start at
  deg p = deg q = 1, then continuation in the degree K (pad with zeros, refit).
- Stage 2, symmetry breaking: the best rotational pair embedded in dense coefficients up to degree D, kicked by small
  noise, refit with every coefficient free.
- The best pair is made exact (korenblum.make_certificate) and certified (korenblum.certify, exact rationals).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from medha.discovery.problems import korenblum as kb  # noqa: E402

ratio_at = kb._NS["ratio_at"]
BETAS = (30.0, 300.0, 3e3, 3e4, 3e5, 3e6)
WARM_BETAS = (3e4, 3e5, 3e6)


class _DeadlineHit(Exception):
    """Raised from the L-BFGS callback once the wall-clock deadline has passed."""


def refine_minima(f, g, r, v, m, cand, iters=30):
    """The angles of the `cand` lowest local minima of the grid values v, refined by golden section."""
    loc = np.nonzero((v <= np.roll(v, 1)) & (v <= np.roll(v, -1)))[0]
    if loc.size == 0:
        loc = np.array([int(np.argmin(v))])
    loc = loc[np.argsort(v[loc])[:cand]]
    h = 2 * math.pi / m
    a, b = loc * h - h, loc * h + h
    phi = (math.sqrt(5) - 1) / 2
    x1, x2 = b - phi * (b - a), a + phi * (b - a)
    v1, v2 = ratio_at(f, g, x1, r), ratio_at(f, g, x2, r)
    for _ in range(iters):
        left = v1 < v2
        a, b = np.where(left, a, x1), np.where(left, x2, b)
        x1, x2, v1, v2 = (np.where(left, b - phi * (b - a), x2), np.where(left, x1, a + phi * (b - a)),
                          np.where(left, 0.0, v2), np.where(left, v1, 0.0))
        vn = ratio_at(f, g, np.where(left, x1, x2), r)
        v1, v2 = np.where(left, vn, v1), np.where(left, v2, vn)
    return np.where(v1 < v2, x1, x2)


class Model:
    """Free coefficients of f at index set I_f and of g at I_g inside dense polynomials of length n."""

    def __init__(self, n, idx_f, idx_g):
        self.n, self.idx_f, self.idx_g = n, np.asarray(idx_f), np.asarray(idx_g)
        self.k = np.arange(1, n + 1)
        self.m = kb._NS["n_angles"](np.zeros(n))
        self.cand = 16
        self.deadline = math.inf                  # fit() stops (mid-L-BFGS, at the next iteration) after this time

    def dense(self, x):
        f = np.zeros(self.n)
        g = np.zeros(self.n)
        f[self.idx_f] = x[:len(self.idx_f)]
        g[self.idx_g] = x[len(self.idx_f):]
        return f, g

    def logq(self, x, c, beta):
        """minus log Q at radius c: soft minimum over the FFT grid of both circles PLUS each circle's refined local
        minima (between grid points; envelope gradient there), so the fit cannot hide in the gaps of the grid."""
        f, g = self.dense(x)
        bf, bg = kb.bergman2(f), kb.bergman2(g)
        if not (bf > 0 and bg > 0):
            return math.inf, np.zeros_like(x)
        n, m, k0 = self.n, self.m, np.arange(self.n)
        vals, rows = [], []
        for r in (c, 1.0):
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                F = np.fft.fft(f * r ** k0, m)
                G = np.fft.fft(g * r ** k0, m)
                v = np.log(np.abs(G) ** 2) - np.log(np.abs(F) ** 2)
            v = np.where(np.isnan(v), np.inf, v)
            th = refine_minima(f, g, r, v, m, self.cand)
            z = r * np.exp(-1j * th)
            P = z[:, None] ** k0[None, :]                     # the refined points' monomials
            Fz, Gz = P @ f, P @ g
            with np.errstate(divide="ignore", invalid="ignore"):
                vz = np.log(np.abs(Gz) ** 2) - np.log(np.abs(Fz) ** 2)
            vals += [v, np.where(np.isnan(vz), np.inf, vz)]
            rows.append((r, F, G, P, Fz, Gz))
        allv = np.concatenate(vals)
        lo = allv.min()
        if not math.isfinite(lo):
            return math.inf, np.zeros_like(x)
        e = np.exp(-beta * (allv - lo))
        w = e / e.sum()
        psi = lo - math.log(e.sum()) / beta - math.log(bg / bf)
        gf = 2 * f / (self.k * bf)
        gg = -2 * g / (self.k * bg)
        off = 0
        for r, F, G, P, Fz, Gz in rows:
            wg = w[off:off + m]
            off += m
            wz = w[off:off + len(Fz)]
            off += len(Fz)
            with np.errstate(divide="ignore", invalid="ignore"):
                af = np.where(np.abs(F) > 0, wg * np.conj(F) / np.abs(F) ** 2, 0)
                ag = np.where(np.abs(G) > 0, wg * np.conj(G) / np.abs(G) ** 2, 0)
                bfz = np.where(np.abs(Fz) > 0, wz * np.conj(Fz) / np.abs(Fz) ** 2, 0)
                bgz = np.where(np.abs(Gz) > 0, wz * np.conj(Gz) / np.abs(Gz) ** 2, 0)
            gf -= 2 * np.real(np.fft.fft(af, m)[:n]) * r ** k0 + 2 * np.real(bfz @ P)
            gg += 2 * np.real(np.fft.fft(ag, m)[:n]) * r ** k0 + 2 * np.real(bgz @ P)
        grad = np.concatenate([gf[self.idx_f], gg[self.idx_g]])
        return -psi, -grad

    def fit(self, x, c, betas=BETAS, maxiter=1500):
        """Hard wall-clock cutoff: the callback raises once self.deadline has passed and fit returns the last accepted
        L-BFGS iterate. The legacy callback(xk) form with a custom exception works on every scipy version (scipy
        >= 1.11's StopIteration convention would not)."""
        last = [None]

        def stop_at_deadline(xk):
            last[0] = np.array(xk, copy=True)
            if time.time() > self.deadline:
                raise _DeadlineHit

        for beta in betas:
            if time.time() > self.deadline:
                break
            last[0] = None
            try:
                res_x = minimize(self.logq, x, args=(c, beta), jac=True, method="L-BFGS-B", callback=stop_at_deadline,
                                 options={"maxiter": maxiter, "ftol": 1e-16, "gtol": 1e-12}).x
            except _DeadlineHit:
                res_x = last[0]
            if np.all(np.isfinite(res_x)):
                x = res_x
            nrm = np.abs(x).max()
            if nrm > 0:
                x = x / nrm
        return x

    def score(self, x):
        f, g = self.dense(x)
        return kb.pair_score(f, g, fine=True)


def descend(model, x, hi, lo=0.55, steps=24, deadline=math.inf):
    """From a feasible pair: fit at c = best - delta (warm start), delta doubled after a gain and quartered after a
    miss; from an infeasible one: bisection on c. The pair score is the truth. Returns (best score, best x)."""
    best_v, best_x = model.score(x), x.copy()
    if not math.isfinite(best_v):
        for _ in range(steps):
            if time.time() > deadline or hi - lo < 2e-9:
                break
            c = 0.5 * (lo + hi) if math.isfinite(hi) else 0.70
            y = model.fit(x, c)
            v = model.score(y)
            if v < best_v:
                best_v, best_x = v, y.copy()
            if v <= c:
                break
            lo = c
        if not math.isfinite(best_v):
            return best_v, best_x
    delta = 1e-5
    for _ in range(steps):
        if time.time() > deadline or delta < 1e-9:
            break
        y = model.fit(best_x, best_v - delta, betas=WARM_BETAS)
        v = model.score(y)
        if v < best_v - 1e-11:
            best_v, best_x = v, y.copy()
            delta *= 2
        else:
            delta /= 4
    return best_v, best_x


def rotational_model(N, s, K):
    n = max(N * K, s + N * K) + 1
    return Model(n, [N * j for j in range(K + 1)], [s + N * j for j in range(K + 1)])


def stage_rotational(N, s, kmax, starts, rng, deadline, log):
    best_v, best_x = math.inf, None
    model = rotational_model(N, s, 1)
    model.deadline = deadline
    for _ in range(starts):
        x0 = np.concatenate([rng.standard_normal(2), [1.0 + 0.3 * rng.standard_normal(), rng.standard_normal()]])
        x0 = model.fit(x0, 0.70)
        v, x = descend(model, x0, math.inf, deadline=deadline)
        if v < best_v:
            best_v, best_x = v, x
    log(f"N={N} s={s} K=1 starts={starts}: {best_v:.10f}")
    for K in range(2, kmax + 1):
        if time.time() > deadline or best_x is None:
            break
        model = rotational_model(N, s, K)
        model.deadline = deadline
        h = len(best_x) // 2
        x = np.concatenate([best_x[:h], [0.0], best_x[h:], [0.0]])
        v, x = descend(model, x, best_v + 1e-3, lo=best_v - 0.01, deadline=deadline)
        if v <= best_v:
            best_v, best_x = v, x
        log(f"N={N} s={s} K={K}: {best_v:.10f}")
    return best_v, best_x, (N, s, len(best_x) // 2 - 1 if best_x is not None else 0)


def stage_dense(f, g, degree, rng, kicks, deadline, log):
    n = degree + 1
    model = Model(n, range(n), range(n))
    model.deadline = deadline
    f0 = np.zeros(n)
    g0 = np.zeros(n)
    f0[:len(f)] = f[:n]
    g0[:len(g)] = g[:n]
    x0 = np.concatenate([f0, g0]) / max(np.abs(f0).max(), np.abs(g0).max())
    best_v, best_x = model.score(x0), x0
    log(f"dense degree {degree}: start {best_v:.10f}")
    for kk in range(kicks):
        if time.time() > deadline:
            break
        amp = (1e-4, 1e-3, 3e-3)[kk % 3]
        x = best_x + amp * rng.standard_normal(best_x.size)
        v, x = descend(model, x, best_v + 2e-3, lo=best_v - 0.005, steps=10, deadline=deadline)
        log(f"  kick {kk} (amp {amp:g}): {v:.10f}")
        if v < best_v:
            best_v, best_x = v, x
    f, g = model.dense(best_x)
    return best_v, f, g


def certify_pair(f, g, log, tries=6):
    cs = kb.pair_score(f, g)
    for t in range(tries):
        cert = kb.make_certificate(f, g)
        if t:
            c = Fraction(cert["c"]) + Fraction(10 ** t, 10 ** 10)
            cert["c"] = f"{c.numerator}/{c.denominator}"
        try:
            t0 = time.time()
            c = kb.certify(cert)
            log(f"certified kappa < {float(c):.10f} (float score {cs:.10f}; {time.time() - t0:.1f} s)")
            return c, cert
        except ValueError as e:
            log(f"certificate at c = {float(Fraction(cert['c'])):.10f} refused: {e}")
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=1200)
    ap.add_argument("--N", default="9,10,11")
    ap.add_argument("--s", type=int, default=1)
    ap.add_argument("--kmax", type=int, default=6)
    ap.add_argument("--starts", type=int, default=6)
    ap.add_argument("--dense-degree", type=int, default=0, help="0: the rotational pair's degree + 10")
    ap.add_argument("--kicks", type=int, default=9)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default="", help="a JSON with float lists f, g: skip stage 1, polish this pair")
    ap.add_argument("--out", default="")
    ap.add_argument("--save", default="", help="write the certificate JSON here")
    a = ap.parse_args()
    t0 = time.time()
    deadline = t0 + a.seconds
    rng = np.random.default_rng(a.seed)
    lines = []

    def log(msg):
        msg = f"[{time.time() - t0:7.1f}s] {msg}"
        print(msg, flush=True)
        lines.append(msg)

    if a.init:
        d = json.loads(Path(a.init).read_text())
        f, g = np.asarray(d["f"], dtype=float), np.asarray(d["g"], dtype=float)
        v_rot, N, s, K = kb.pair_score(f, g, fine=True), 0, 0, 0
        log(f"start from {a.init}: {v_rot:.10f}")
    else:
        Ns = [int(x) for x in a.N.split(",")]
        rot = []
        share = 0.4 * a.seconds / len(Ns)
        for i, N in enumerate(Ns):
            v, x, meta = stage_rotational(N, a.s, a.kmax, a.starts, rng, t0 + (i + 1) * share, log)
            rot.append((v, x, meta))
        rot = [r for r in rot if r[1] is not None]
        if not rot:
            log("no feasible rotational pair")
            return
        v_rot, x_rot, (N, s, K) = min(rot, key=lambda r: r[0])
        f, g = rotational_model(N, s, K).dense(x_rot)
        log(f"best rotational: N={N} s={s} K={K}: {v_rot:.10f}")
    degree = a.dense_degree or (len(f) - 1 + 10)
    v_dense, fd, gd = stage_dense(f, g, degree, rng, a.kicks, deadline, log)
    if v_dense < v_rot:
        f, g, v = fd, gd, v_dense
    else:
        v = v_rot
    log(f"best float score {v:.10f} (Wang 2008: {kb.WANG_2008})")
    c, cert = certify_pair(f, g, log)
    out = {"problem": "68a", "float_score": v, "rotational": {"N": N, "s": s, "K": K, "score": v_rot},
           "dense": {"degree": degree, "score": v_dense},
           "f": [float(x) for x in f], "g": [float(x) for x in g], "certified": str(c) if c is not None else None,
           "certified_float": float(c) if c is not None else None, "record": kb.WANG_2008,
           "beats_record": bool(c is not None and c < Fraction(str(kb.WANG_2008))),
           "seconds": round(time.time() - t0, 1), "log": lines}
    if cert is not None and a.save:
        Path(a.save).parent.mkdir(parents=True, exist_ok=True)
        Path(a.save).write_text(json.dumps({"problem": "68a", "statement": "kappa < c (korenblum.certify)",
                                            "method": "scripts/eval/opt_68a.py (classical)", **cert,
                                            "certified_float": float(c), "float_score": v}, indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
