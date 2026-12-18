"""Seed program for problem 6.61 (ring loading discrepancy): local search with an exact-in-structure float scorer.

Used as TEXT (RingLoading661.seed_program): it must run alone inside medha.core.runner (numpy, math, time only), return
within budget_s, and return a valid construction (a list of m pairs [u, v], u, v >= 0, u + v <= 1) for any budget.

alpha(u, v) = min over z in prod {v_k, -u_k} of max_{1<=k<=m-1} |2 P_k - S| is computed by meet in the middle: each half
enumerates its 2^(m/2) sign choices (total, max and min partial sum); a pair's value is
max(2 max(P) - S, S - 2 min(P)). Moves: Gaussian kicks to 1-3 coordinates (optionally mirrored to keep the symmetry
(u_i, v_i) = (v_{m+1-i}, u_{m+1-i}) of the best known instance), accepted when alpha does not drop; the step size adapts
to the acceptance rate; on long stagnation a pair is inserted (alpha never drops when m grows) up to M_MAX.
"""

import math
import time

import numpy as np

M_MAX = 20


def search(best, budget_s, seed):
    t_end = time.time() + 0.85 * budget_s
    rng = np.random.default_rng(seed)
    if isinstance(best, dict):
        den = float(best["den"])
        u = np.array(best["u"], dtype=float) / den
        v = np.array(best["v"], dtype=float) / den
    else:
        u = np.array([p[0] for p in best], dtype=float)
        v = np.array([p[1] for p in best], dtype=float)
    if len(u) < 12:                                      # too short to beat 1.1: pad with random pairs up to m = 15
        k = 15 - len(u)
        u, v = np.concatenate([u, rng.random(k) * 0.6]), np.concatenate([v, rng.random(k) * 0.6])

    def half(hi, lo, ranged):
        h = len(hi)
        bits = (np.arange(1 << h)[:, None] >> np.arange(h)[None, :]) & 1
        P = np.cumsum(np.where(bits == 1, hi[None, :], lo[None, :]), axis=1)
        if ranged == 0:
            return P[:, -1], np.full(len(P), -1e9), np.full(len(P), 1e9)
        return P[:, -1], P[:, :ranged].max(1), P[:, :ranged].min(1)

    def alpha(u, v):
        m = len(u)
        h = m // 2
        t1, x1, n1 = half(v[:h], -u[:h], h)
        t2, x2, n2 = half(v[h:], -u[h:], m - h - 1)
        S = t1[:, None] + t2[None, :]
        pmax = np.maximum(x1[:, None], t1[:, None] + x2[None, :])
        pmin = np.minimum(n1[:, None], t1[:, None] + n2[None, :])
        return float(np.maximum(2 * pmax - S, S - 2 * pmin).min())

    def fix(u, v):
        u, v = np.clip(u, 0.0, 1.0), np.clip(v, 0.0, 1.0)
        s = u + v
        over = s > 1.0
        u[over] /= s[over]
        v[over] /= s[over]
        return u, v

    u, v = fix(u, v)
    cur = alpha(u, v)
    best_u, best_v, best_a = u.copy(), v.copy(), cur
    sigma, acc, tries, stale = 0.02, 0, 0, 0
    while time.time() < t_end:
        m = len(u)
        nu, nv = u.copy(), v.copy()
        sym = rng.random() < 0.5
        for _ in range(int(rng.integers(1, 4))):
            i = int(rng.integers(0, m))
            du, dv = rng.normal(0, sigma, 2)
            nu[i] += du
            nv[i] += dv
            if sym:
                j = m - 1 - i
                nu[j], nv[j] = nv[i], nu[i]
        nu, nv = fix(nu, nv)
        a = alpha(nu, nv)
        tries += 1
        if a >= cur:
            if a > cur + 1e-12:
                stale = 0
            u, v, cur = nu, nv, a
            acc += 1
        else:
            stale += 1
        if cur > best_a:
            best_u, best_v, best_a = u.copy(), v.copy(), cur
        if tries == 100:                                 # adapt the step to ~20% acceptance
            sigma *= 1.5 if acc > 20 else 0.7
            sigma = min(max(sigma, 1e-7), 0.2)
            acc, tries = 0, 0
        if stale > 3000:
            stale = 0
            if m < M_MAX and rng.random() < 0.5:         # grow: insert a copy of a random pair
                i = int(rng.integers(0, m))
                u = np.insert(best_u, i, best_u[i])
                v = np.insert(best_v, i, best_v[i])
            else:                                        # restart from the best with a fresh step size
                u, v = best_u.copy(), best_v.copy()
            u, v = fix(u, v)
            cur = alpha(u, v)
            sigma = 0.02
    return [[float(a), float(b)] for a, b in zip(best_u, best_v)]
