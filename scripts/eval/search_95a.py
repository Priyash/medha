"""Ring loading lower bound (95a = our 6.61): cutting-plane LP search over the instance, exact rational certificate.

alpha(u, v) = min over z in prod {v_i, -u_i} of f_z(u, v),  f_z = max_{1<=k<=m-1} |2 P_k(z) - S(z)|.
Each f_z is convex piecewise linear in x = (u, v), so picking for every z the linear piece active at the current x
(its witness (k, sign)) gives a linear minorant; maximising alpha subject to alpha <= witness piece for every z in a
working set Z (plus 0 <= u, v, u_i + v_i <= 1 and a trust region) is an LP whose optimum never lowers min_{z in Z} f_z
(a DCA / convex-concave step). Z grows by cutting planes: after every step the exact float scorer returns the z whose
f_z lies below the LP value. Restarts perturb the instance; continuation in m inserts a pair (alpha cannot drop).
The best instance is rationalised (small-denominator snapping of every coordinate) and certified with the exact
integer scorer of medha/discovery/problems/ring_loading.py.

Other modes: --switches (witness-switch moves on binding z), basin hopping (--temp, --restart), --smooth (soft-min
L-BFGS annealing before the LP, m <= 18), --sym (mirror symmetry enforced in the LP), --grid D (simulated annealing on
(1/D)Z with the integer scorer). 95a's "every k" reading (k = 0..m adds |S|) equals 6.61 at m + 1 with (0, 0) appended,
so 6.61 values are valid 95a lower bounds (tests/test_search_95a.py).

    python scripts/eval/search_95a.py --m 14 --minutes 5 --seed 0 --out /tmp/rl95a_m14.json
    python scripts/eval/search_95a.py --m 17 --minutes 5 --start seed.json --restart 60 --temp 0.002 --out /tmp/o.json

Result of the first session (20 Dec 2026, ~50 CPU-minutes): 47/42 at m = 15, 16 (49/44), 17, 19 (seeded from 47/42),
11/10 at m = 12-13, 12/11 at m = 14 from random starts; the published 9/8 was not rediscovered and not beaten.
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
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from medha.discovery.problems.ring_loading import alpha_exact  # noqa: E402

CHUNK = 1 << 21


def _half(hi, lo, ranged):
    h = len(hi)
    bits = (np.arange(1 << h, dtype=np.int64)[:, None] >> np.arange(h, dtype=np.int64)[None, :]) & 1
    P = np.cumsum(np.where(bits == 1, hi[None, :], lo[None, :]), axis=1)
    if ranged == 0:
        return P[:, -1], np.full(len(P), -1e18), np.full(len(P), 1e18)
    return P[:, -1], P[:, :ranged].max(1), P[:, :ranged].min(1)


def scan(u, v, thresh, cap):
    """(alpha, list of z bitmasks with f_z < thresh, lowest first, at most cap). Bit i set means z_i = v_i."""
    m = len(u)
    h = m // 2
    t1, x1, n1 = _half(v[:h], -u[:h], h)
    t2, x2, n2 = _half(v[h:], -u[h:], m - h - 1)
    rows = max(1, CHUNK // len(t2))
    best = math.inf
    found_val, found_z = [], []
    for i in range(0, len(t1), rows):
        T1 = t1[i:i + rows, None]
        S = T1 + t2[None, :]
        pmax = np.maximum(x1[i:i + rows, None], T1 + x2[None, :])
        pmin = np.minimum(n1[i:i + rows, None], T1 + n2[None, :])
        val = np.maximum(2 * pmax - S, S - 2 * pmin)
        best = min(best, float(val.min()))
        idx = np.flatnonzero(val < thresh)
        if len(idx):
            vals = val.flat[idx]
            if len(idx) > cap:
                sel = np.argpartition(vals, cap)[:cap]
                idx, vals = idx[sel], vals[sel]
            a = i + idx // len(t2)
            b = idx % len(t2)
            found_z.append(a | (b << h))
            found_val.append(vals)
    if found_z:
        z = np.concatenate(found_z)
        fv = np.concatenate(found_val)
        order = np.argsort(fv)[:cap]
        return best, [int(q) for q in z[order]]
    return best, []


def zbits(z, m):
    return np.array([(z >> i) & 1 for i in range(m)], dtype=np.int64)


def witnesses(B, u, v):
    """Active piece (k, s) of every z in B at (u, v): returns arrays k (1..m-1) and s (+-1)."""
    c = np.where(B == 1, v[None, :], -u[None, :])
    P = np.cumsum(c, axis=1)
    S = P[:, -1:]
    D = 2 * P[:, :-1] - S                               # k = 1..m-1
    absD = np.abs(D)
    k = absD.argmax(1)
    s = np.sign(D[np.arange(len(B)), k])
    s[s == 0] = 1
    return k + 1, s


SYM = False


def lp_step(B, ks, ss, u0, v0, r, m, duals=False):
    """max alpha s.t. alpha <= s*(sum_{i<=k} c_i - sum_{i>k} c_i) for each row, box, u+v<=1, |x - x0|_inf <= r."""
    n = len(B)
    sgn = np.where(np.arange(m)[None, :] < ks[:, None], 1.0, -1.0) * ss[:, None]   # (n, m)
    Au = np.where(B == 0, sgn, 0.0)        # c_i = -u_i -> coefficient on u_i is -sgn; constraint alpha - piece <= 0
    Av = np.where(B == 1, -sgn, 0.0)       # c_i = v_i  -> coefficient on v_i is +sgn
    A = np.hstack([Au, Av, np.ones((n, 1))])
    b = np.zeros(n)
    A2 = np.hstack([np.eye(m), np.eye(m), np.zeros((m, 1))])
    A = np.vstack([A, A2])
    b = np.concatenate([b, np.ones(m)])
    x0 = np.concatenate([u0, v0])
    bounds = [(max(0.0, x - r), min(1.0, x + r)) for x in x0] + [(None, None)]
    c = np.zeros(2 * m + 1)
    c[-1] = -1.0
    Aeq = beq = None
    if SYM:                                             # u_i = v_{m+1-i}
        Aeq = np.zeros((m, 2 * m + 1))
        for i in range(m):
            Aeq[i, i] = 1.0
            Aeq[i, m + (m - 1 - i)] = -1.0
        beq = np.zeros(m)
    res = linprog(c, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=beq, bounds=bounds, method="highs")
    if res.status != 0:
        return None
    x = res.x
    if duals:
        return np.clip(x[:m], 0, 1), np.clip(x[m:2 * m], 0, 1), x[-1], res.ineqlin.marginals[:n]
    return np.clip(x[:m], 0, 1), np.clip(x[m:2 * m], 0, 1), x[-1]


def all_pieces(b, u, v):
    """All (value, k, s) pieces of one z at (u, v), largest first."""
    c = np.where(b == 1, v, -u)
    P = np.cumsum(c)
    D = 2 * P[:-1] - P[-1]
    out = [(float(d), k + 1, 1) for k, d in enumerate(D)] + [(float(-d), k + 1, -1) for k, d in enumerate(D)]
    out.sort(reverse=True)
    return out


def switch_pass(u, v, a, Z, m, rng, t_end, cap, tries=3, r=0.1):
    """Tabu-like move on the witness assignment: for each binding z (non-zero LP dual), try its next-best pieces."""
    keys = list(Z)
    B = np.array([zbits(z, m) for z in keys], dtype=np.int64)
    ks, ss = witnesses(B, u, v)
    out = lp_step(B, ks, ss, u, v, r, m, duals=True)
    if out is None:
        return None
    marg = out[3]
    binding = np.flatnonzero(marg < -1e-9)
    rng.shuffle(binding)
    for j in binding:
        alts = [p for p in all_pieces(B[j], u, v) if not (p[1] == ks[j] and p[2] == ss[j])][:tries]
        for _, k2, s2 in alts:
            if time.time() > t_end:
                return None
            ks2, ss2 = ks.copy(), ss.copy()
            ks2[j], ss2[j] = k2, s2
            o = lp_step(B, ks2, ss2, u, v, r, m)
            if o is None:
                continue
            u1, v1 = fixbox(o[0], o[1])
            a1, new = scan(u1, v1, o[2] - 1e-12, cap)
            for z in new:
                Z[z] = True
            if a1 > a + 1e-12:
                return u1, v1, a1
    return None


def fixbox(u, v):
    u, v = np.clip(u, 0.0, 1.0), np.clip(v, 0.0, 1.0)
    s = u + v
    over = s > 1.0
    u[over] /= s[over]
    v[over] /= s[over]
    return u, v


def local_opt(u, v, t_end, rng, cap=400, zmax=6000, switches=0):
    m = len(u)
    a, zs = scan(u, v, math.inf, cap)
    a0, Z = a, {}
    for z in zs[:cap]:
        Z[z] = True
    for _ in range(switches + 1):
        u, v, a, Z = dca(u, v, a, Z, t_end, cap, zmax)
        if _ == switches:
            break
        sw = switch_pass(u, v, a, Z, m, rng, t_end, cap)
        if sw is None:
            break
        u, v, a = sw
    return u, v, a, a0


def dca(u, v, a, Z, t_end, cap, zmax):
    m = len(u)
    r = 0.05
    stall = 0
    while time.time() < t_end and r > 1e-7 and stall < 25:
        B = np.array([zbits(z, m) for z in Z], dtype=np.int64)
        ks, ss = witnesses(B, u, v)
        out = lp_step(B, ks, ss, u, v, r, m)
        if out is None:
            r *= 0.5
            stall += 1
            continue
        u1, v1, alp = out
        u1, v1 = fixbox(u1, v1)
        a1, new = scan(u1, v1, alp - 1e-12, cap)
        for z in new:
            Z[z] = True
        if len(Z) > zmax:                               # drop the z with the most slack at the current point
            keys = list(Z)
            Bk = np.array([zbits(z, m) for z in keys], dtype=np.int64)
            c = np.where(Bk == 1, v[None, :], -u[None, :])
            P = np.cumsum(c, axis=1)
            f = np.abs(2 * P[:, :-1] - P[:, -1:]).max(1)
            keep = np.argsort(f)[: zmax // 2]
            Z = {keys[j]: True for j in keep}
        if a1 > a + 1e-12:
            u, v, a = u1, v1, a1
            r = min(0.2, r * 1.5)
            stall = 0
        else:
            r *= 0.5
            stall += 1
    return u, v, a, Z


def rationalise(u, v, alpha_float):
    """Best exact alpha over several snappings: limit_denominator per coordinate and floor to a 2^k grid."""
    m = len(u)
    best = (Fraction(-1), None)
    cands = []
    for D in (16, 32, 48, 64, 96, 128, 240, 256, 420, 512, 840, 1024, 2048, 2520, 4096, 5040, 1 << 16, 1 << 20):
        U = [int(round(x * D)) for x in u]
        V = [int(round(x * D)) for x in v]
        for i in range(m):
            while U[i] + V[i] > D:
                if U[i] >= V[i]:
                    U[i] -= 1
                else:
                    V[i] -= 1
        cands.append((D, U, V))
    for maxd in (16, 32, 64, 100, 200, 500, 1000):
        fu = [Fraction(float(x)).limit_denominator(maxd) for x in u]
        fv = [Fraction(float(x)).limit_denominator(maxd) for x in v]
        if any(a + b > 1 or a < 0 or b < 0 for a, b in zip(fu, fv)):
            continue
        D = math.lcm(*[q.denominator for q in fu + fv])
        if D > (1 << 40):
            continue
        cands.append((D, [int(q * D) for q in fu], [int(q * D) for q in fv]))
    for D, U, V in cands:
        if min(U + V) < 0:
            continue
        g = math.gcd(D, *U, *V)
        D, U, V = D // g, [x // g for x in U], [x // g for x in V]
        ex, _ = alpha_exact(U, V, D)
        if ex > best[0]:
            best = (ex, {"den": D, "u": U, "v": V})
    return best


def _allbits(m):
    return ((np.arange(1 << m, dtype=np.int64)[:, None] >> np.arange(m, dtype=np.int64)[None, :]) & 1).astype(bool)


def smooth_anneal(u, v, temps=(0.05, 0.02, 0.008, 0.003), iters=150):
    """Maximise the soft-min over all z of the soft-max over (k, sign) of +-D_k with L-BFGS-B, annealing the
    temperature; x = (t, p) with u = t p, v = t (1 - p) keeps 0 <= u, v, u + v <= 1. Only for m <= 18."""
    from scipy.optimize import minimize
    from scipy.special import logsumexp
    m = len(u)
    bits = _allbits(m)
    tri = np.where(np.arange(m)[:, None] <= np.arange(m - 1)[None, :], 1.0, -1.0)   # (i, k): dD_k/dc_i
    t0 = np.clip(u + v, 1e-3, 1.0)
    p0 = np.clip(u / t0, 0.0, 1.0)
    x0 = np.concatenate([t0, p0])

    def fg(x, T):
        t, p = x[:m], x[m:]
        uu, vv = t * p, t * (1 - p)
        C = np.where(bits, vv[None, :], -uu[None, :])
        D = C @ tri                                               # (2^m, m-1)
        E = np.concatenate([D, -D], axis=1) / T
        lse = logsumexp(E, axis=1)
        f = T * lse                                               # soft max over pieces
        pw = np.exp(E - lse[:, None])
        F = -T * logsumexp(-f / T)
        w = np.exp(-(f - F) / T)                                  # soft-min weights
        gD = w[:, None] * (pw[:, :m - 1] - pw[:, m - 1:])
        gC = gD @ tri.T                                           # (2^m, m)
        gu = -(gC * ~bits).sum(0)
        gv = (gC * bits).sum(0)
        gt = gu * p + gv * (1 - p)
        gp = gu * t - gv * t
        return -F, -np.concatenate([gt, gp])

    x = x0
    for T in temps:
        res = minimize(fg, x, args=(T,), jac=True, method="L-BFGS-B", bounds=[(0, 1)] * (2 * m),
                       options={"maxiter": iters})
        x = res.x
    t, p = x[:m], x[m:]
    return fixbox(t * p, t * (1 - p))


def insert_pair(u, v, rng):
    m = len(u)
    pos = int(rng.integers(0, m + 1))
    a = rng.random() * 0.6
    b = rng.random() * (1 - a)
    if rng.random() < 0.5:
        a, b = b, a
    return np.insert(u, pos, a), np.insert(v, pos, b)


def symmetrise(u, v):
    return (u + v[::-1]) / 2, (v + u[::-1]) / 2


def scan_int(U, V):
    """Integer alpha numerator and the number of minimising z (meet in the middle, all 2^m values)."""
    m = len(U)
    h = m // 2
    t1, x1, n1 = _half(V[:h], -U[:h], h)
    t2, x2, n2 = _half(V[h:], -U[h:], m - h - 1)
    S = t1[:, None] + t2[None, :]
    pmax = np.maximum(x1[:, None], t1[:, None] + x2[None, :])
    pmin = np.minimum(n1[:, None], t1[:, None] + n2[None, :])
    val = np.maximum(2 * pmax - S, S - 2 * pmin)
    a = val.min()
    return int(a), int((val == a).sum())


def grid_sa(m, D, t_stop, rng, init=None, lam=0.25, T0=1.5, T1=0.15, sweep=20000, log=print):
    """Simulated annealing on the grid (1/D)Z: energy = alpha numerator - lam * log(number of minimising z)."""
    best = (-1, None)
    while time.time() < t_stop:
        if init is not None and rng.random() < 0.5:
            U, V = init[0].copy(), init[1].copy()
        else:
            U = rng.integers(0, D + 1, m)
            V = np.array([rng.integers(0, D - x + 1) for x in U])
        a, c = scan_int(U, V)
        e = a - lam * math.log(c)
        for it in range(sweep):
            if time.time() > t_stop:
                break
            T = T0 * (T1 / T0) ** (it / sweep)
            i = int(rng.integers(m))
            U2, V2 = U.copy(), V.copy()
            r = rng.random()
            if r < 0.35:
                U2[i] = min(max(U2[i] + rng.choice((-1, 1)), 0), D - V2[i])
            elif r < 0.7:
                V2[i] = min(max(V2[i] + rng.choice((-1, 1)), 0), D - U2[i])
            elif r < 0.85:                                  # slide along u + v = const
                d = rng.choice((-1, 1))
                if 0 <= U2[i] + d and 0 <= V2[i] - d:
                    U2[i] += d
                    V2[i] -= d
            else:
                U2[i] = rng.integers(0, D + 1)
                V2[i] = rng.integers(0, D - U2[i] + 1)
            a2, c2 = scan_int(U2, V2)
            e2 = a2 - lam * math.log(c2)
            if e2 >= e or rng.random() < math.exp((e2 - e) / T):
                U, V, a, e = U2, V2, a2, e2
                if a > best[0]:
                    best = (a, (U.copy(), V.copy()))
                    log(f"[grid m={m} D={D}] alpha {a}/{D} = {a / D:.6f}")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=14)
    ap.add_argument("--minutes", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", default="random", help="random | alphaevolve | path to a json {den,u,v}")
    ap.add_argument("--sym", action="store_true", help="symmetrise starts ((u_i,v_i) = (v_{m+1-i},u_{m+1-i}))")
    ap.add_argument("--switches", type=int, default=20, help="witness-switch moves per local optimisation")
    ap.add_argument("--temp", type=float, default=0.003, help="basin-hopping temperature")
    ap.add_argument("--restart", type=int, default=300, help="fresh start after this many non-improving hops")
    ap.add_argument("--smooth", action="store_true", help="soft-min/soft-max L-BFGS annealing before each LP polish")
    ap.add_argument("--grid", type=int, default=0, help="simulated annealing on the grid (1/D)Z instead of the LP")
    ap.add_argument("--noise", type=float, default=0.002, help="Gaussian noise on a seeded start")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    global SYM
    SYM = args.sym
    t_stop = time.time() + 60 * args.minutes
    m = args.m

    def start():
        if args.start == "random":
            u = rng.random(m) * 0.7
            v = rng.random(m) * 0.7
        else:
            p = ROOT / "data/constructions/6.61_alphaevolve_published.json" if args.start == "alphaevolve" \
                else Path(args.start)
            d = json.loads(p.read_text())
            d = d.get("construction", d)
            u = np.array(d["u"], float) / d["den"]
            v = np.array(d["v"], float) / d["den"]
            while len(u) < m:                           # small inserted pairs keep alpha near the seed's value
                pos = int(rng.integers(0, len(u) + 1))
                u, v = np.insert(u, pos, rng.random() * 0.05), np.insert(v, pos, rng.random() * 0.05)
            u = u + rng.normal(0, args.noise, len(u))
            v = v + rng.normal(0, args.noise, len(v))
        if args.sym:
            u, v = symmetrise(u, v)
        return fixbox(u, v)

    if args.grid:
        init = None
        if args.start not in ("random", "alphaevolve"):
            d = json.loads(Path(args.start).read_text())
            d = d.get("construction", d)
            init = (np.array(d["u"]) * args.grid // d["den"], np.array(d["v"]) * args.grid // d["den"])
        a, (U, V) = grid_sa(m, args.grid, t_stop, rng, init=init)
        g = math.gcd(args.grid, *[int(x) for x in U], *[int(x) for x in V])
        cons = {"den": args.grid // g, "u": [int(x) // g for x in U], "v": [int(x) // g for x in V]}
        ex, _ = alpha_exact(cons["u"], cons["v"], cons["den"])
        rec = {"m": m, "alpha": f"{ex.numerator}/{ex.denominator}", "alpha_float": float(ex),
               "beats_9_8": ex > Fraction(9, 8), "construction": cons, "seed": args.seed, "mode": f"grid {args.grid}"}
        Path(args.out).write_text(json.dumps(rec))
        print(json.dumps({k: rec[k] for k in ("m", "alpha", "alpha_float", "beats_9_8")}))
        return
    best_f, best_uv = -1.0, None
    cur_f, cur_uv, since = -1.0, None, 0
    runs = 0
    while time.time() < t_stop:
        if cur_uv is not None and since > args.restart:
            cur_f, cur_uv, since = -1.0, None, 0
        if cur_uv is not None and rng.random() < 0.85:     # basin hopping from the current state
            u, v = cur_uv[0].copy(), cur_uv[1].copy()
            if rng.random() < 0.5:
                sc = 10 ** rng.uniform(-3, -1)
                u, v = u + rng.normal(0, sc, m), v + rng.normal(0, sc, m)
            else:                                       # re-draw one to three pairs
                for i in rng.choice(m, size=int(rng.integers(1, 4)), replace=False):
                    u[i], v[i] = rng.random() * 0.8, rng.random() * 0.8
            if args.sym:
                u, v = symmetrise(u, v)
            u, v = fixbox(u, v)
        else:
            u, v = start()
        if args.smooth and m <= 18:
            u, v = smooth_anneal(u, v)
        u, v, a, a0 = local_opt(u, v, min(t_stop, time.time() + 120), rng, switches=args.switches)
        runs += 1
        since += 1
        if cur_uv is None or a >= cur_f - args.temp * abs(math.log(rng.random() + 1e-300)):
            if a > cur_f + 1e-12:
                since = 0
            cur_f, cur_uv = a, (u.copy(), v.copy())
        if a > best_f + 1e-12:
            best_f, best_uv = a, (u.copy(), v.copy())
            print(f"[m={m} run {runs}] float alpha {a:.10f} (start {a0:.4f})", flush=True)
    u, v = best_uv
    ex, cons = rationalise(u, v, best_f)
    rec = {"m": m, "float_alpha": best_f, "alpha": f"{ex.numerator}/{ex.denominator}", "alpha_float": float(ex),
           "beats_9_8": ex > Fraction(9, 8), "construction": cons, "runs": runs, "seed": args.seed}
    Path(args.out).write_text(json.dumps(rec))
    print(json.dumps({k: rec[k] for k in ("m", "float_alpha", "alpha", "alpha_float", "beats_9_8", "runs")}))


if __name__ == "__main__":
    main()
