"""Problem 6.61 of Georgiev, Gomez-Serrano, Tao and Wagner (2025): the ring loading discrepancy, lower bound on C_6.61.

C_{6.61} is the infimum of the alpha such that for all m and non-negative u_1..u_m, v_1..v_m with u_i + v_i <= 1 there
are z_k in {v_k, -u_k} with |sum_{i<=k} z_i - sum_{i>k} z_i| <= alpha for every k (Schrijver, Seymour and Winkler;
paper text L3496-3538). So every instance (u, v) gives the lower bound

    C_{6.61} >= alpha(u, v) = min over z of max_{1<=k<=m-1} |2 P_k - S|,   P_k = z_1 + ... + z_k,  S = P_m.

Known: 101/100 <= C <= 3/2 (SSW), 11/10 <= C <= 19/14 (Skutella 2016, prior best); AlphaEvolve 1.119 with m = 15 (its
verifier capped m at 18 because it enumerated all 2^m choices). The instance is in google-deepmind/
alphaevolve_repository_of_problems (experiments/ring_loading_problem), copied to data/constructions/
6.61_alphaevolve_published.json. We use k = 1..m-1 as AlphaEvolve's verifier does; adding k = m (the term |S|) could
only raise alpha, so our value is a valid lower bound under either reading of "every k".

Construction: {"den": D, "u": [U_1..U_m], "v": [V_1..V_m]} with integers 1 <= D <= 2^40, U_i, V_i >= 0 and
U_i + V_i <= D, meaning u_i = U_i/D, v_i = V_i/D; 2 <= m <= 26. A list of [u_i, v_i] numbers is also accepted and is
snapped DOWN to multiples of 2^-32 first (floor of each coordinate, which keeps u_i + v_i <= 1 whenever the original
sum is below 1 + 2^-32); the snapped instance is what gets certified. alpha is computed exactly in int64 by a
meet-in-the-middle over the two halves of z (2^(m/2) states each, 2^m pairs in chunks), and reported rounded down.
"""

from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path

import numpy as np

from ..problem import Problem, Score

MAX_M = 26
MAX_DEN = 1 << 40
SNAP = 1 << 32
PAIRS_PER_CHUNK = 1 << 21
BIG = 1 << 60


def _half(z_hi: np.ndarray, z_lo: np.ndarray, ranged: int):
    """For one half: all 2^h sign choices (bit 1 -> z_hi, bit 0 -> z_lo): the total, and max/min of the first `ranged`
    partial sums (BIG sentinels when ranged == 0), plus the choice bits."""
    h = len(z_hi)
    bits = (np.arange(1 << h, dtype=np.int64)[:, None] >> np.arange(h, dtype=np.int64)[None, :]) & 1
    Z = np.where(bits == 1, z_hi[None, :], z_lo[None, :])
    P = np.cumsum(Z, axis=1)
    total = P[:, -1]
    if ranged == 0:
        return total, np.full(len(P), -BIG), np.full(len(P), BIG), bits
    return total, P[:, :ranged].max(1), P[:, :ranged].min(1), bits


def alpha_exact(U, V, den: int) -> tuple[Fraction, list[int]]:
    """min_z max_{1<=k<=m-1} |2 P_k - S| / den exactly, and a minimising choice (1: z_k = v_k, 0: z_k = -u_k)."""
    U = np.asarray(U, dtype=np.int64)
    V = np.asarray(V, dtype=np.int64)
    m = len(U)
    h = m // 2
    t1, mx1, mn1, b1 = _half(V[:h], -U[:h], h)                     # k = 1..h
    t2, mx2, mn2, b2 = _half(V[h:], -U[h:], m - h - 1)             # k = h+1..m-1 (relative partial sums)
    best, arg = None, None
    rows = max(1, PAIRS_PER_CHUNK // len(t2))
    for i in range(0, len(t1), rows):
        T1, X1, N1 = t1[i:i + rows, None], mx1[i:i + rows, None], mn1[i:i + rows, None]
        S = T1 + t2[None, :]
        pmax = np.maximum(X1, T1 + mx2[None, :])
        pmin = np.minimum(N1, T1 + mn2[None, :])
        val = np.maximum(2 * pmax - S, S - 2 * pmin)
        j = int(val.argmin())
        v = int(val.flat[j])
        if best is None or v < best:
            best, arg = v, (i + j // len(t2), j % len(t2))
    choice = [int(x) for x in b1[arg[0]]] + [int(x) for x in b2[arg[1]]]
    return Fraction(best, den), choice


def alpha_brute(u, v) -> Fraction:
    """The definition, by enumeration with Fractions (for tests; m <= 12)."""
    import itertools
    u = [Fraction(x) for x in u]
    v = [Fraction(x) for x in v]
    m = len(u)
    best = None
    for z in itertools.product(*[(vi, -ui) for ui, vi in zip(u, v)]):
        S = sum(z)
        P = list(itertools.accumulate(z))
        val = max(abs(2 * P[k - 1] - S) for k in range(1, m))
        best = val if best is None or val < best else best
    return best


def floor_fraction_to_float(q: Fraction) -> float:
    f = float(q)
    while Fraction(f) > q:
        f = math.nextafter(f, -math.inf)
    return f


def normalise(construction) -> tuple[int, list[int], list[int]] | str:
    """(den, U, V) with integers, or the reason the construction is not valid."""
    if isinstance(construction, dict):
        den, U, V = construction.get("den"), construction.get("u"), construction.get("v")
        if isinstance(den, bool) or not isinstance(den, (int, np.integer)) or not 1 <= int(den) <= MAX_DEN:
            return f"den must be an integer in 1..2^40, got {den!r}"
        if not isinstance(U, (list, tuple)) or not isinstance(V, (list, tuple)) or len(U) != len(V):
            return "u and v must be lists of the same length"
        for x in list(U) + list(V):
            if isinstance(x, bool) or not isinstance(x, (int, np.integer)):
                return f"u and v must hold integers (numerators over den): {x!r}"
        den, U, V = int(den), [int(x) for x in U], [int(x) for x in V]
    elif isinstance(construction, (list, tuple)):
        den, U, V = SNAP, [], []
        for p in construction:
            if not isinstance(p, (list, tuple)) or len(p) != 2:
                return f"not a pair [u, v]: {p!r}"
            for x in p:
                if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)) or not math.isfinite(x):
                    return f"not a finite number: {x!r}"
            U.append(math.floor(Fraction(float(p[0])) * SNAP))
            V.append(math.floor(Fraction(float(p[1])) * SNAP))
    else:
        return "not a dict {den, u, v} or a list of [u, v] pairs"
    if not 2 <= len(U) <= MAX_M:
        return f"m = {len(U)} is outside 2..{MAX_M}"
    for i, (a, b) in enumerate(zip(U, V)):
        if a < 0 or b < 0:
            return f"pair {i + 1} has a negative entry"
        if a + b > den:
            return f"pair {i + 1} has u + v > 1 ({a} + {b} > {den})"
    return den, U, V


class RingLoading661(Problem):
    key = "6.61"
    title = "ring loading discrepancy (lower bound on C_6.61)"
    direction = "max"
    prior_best = 1.1                       # Skutella 2016: 11/10 (L3521-3526)
    # AlphaEvolve's float instance scores 1.11904756847 exactly (1.11904756888 after snapping to 2^-32), 5e-8 below
    # 47/42 = 1.1190476190...; its pair sums are 20/21, 19/21, 37/42, 1/2, 1, so it approximates a denominator-42
    # instance. The bar is 47/42 rounded up, so that rationalising their instance cannot count as a record.
    best_known = 1.119047619047619
    source = ("Georgiev, Gomez-Serrano, Tao, Wagner 2025, Problem 6.61 (L3496-3538): prior best 11/10 (Skutella 2016), "
              "current best AlphaEvolve 'at least 1.119' with m = 15 (instance in google-deepmind/"
              "alphaevolve_repository_of_problems, experiments/ring_loading_problem; status.json lists 61 as a world "
              "record); upper bound 19/14")
    hints = (
        "alpha can only grow with m (append a pair (0, 0)), and AlphaEvolve stopped at m = 15 because its scorer "
        "enumerated 2^m choices; the exact scorer here handles m up to 26.",
        "AlphaEvolve's instance is symmetric: (u_i, v_i) = (v_{m+1-i}, u_{m+1-i}), with the middle pair (1/2, 1/2) and "
        "pairs near (25/28, 1/17), (4/9, 5/9), (14/29, 8/19), (1/3, 2/3), (11/42, 5/21), (9/28, 19/28), (31/42, 1/7); "
        "its pair sums are 20/21, 1, 19/21, 1, 1/2, 1, 37/42, 1 and its alpha is 5e-8 below 47/42 (the repository's "
        "instance).",
        "Skutella found 11/10 by checking hundreds of millions of instances with a very special structure; AlphaEvolve's "
        "gain came from letting the search decide which patterns to try (L3534-3538).",
        "alpha is a min over 2^m sign choices of a max over k, so it is piecewise linear in (u, v): local moves that "
        "keep several optimal z tied (raise all of them together) work better than moving one coordinate.",
    )

    def describe(self) -> str:
        return (
            "Choose m and non-negative numbers u_1..u_m, v_1..v_m with u_i + v_i <= 1 to make\n"
            "    alpha(u, v) = min over z in {v_1, -u_1} x ... x {v_m, -u_m} of max_{1<=k<=m-1} "
            "|z_1 + ... + z_k - (z_{k+1} + ... + z_m)|\n"
            "as large as possible; every instance proves C_6.61 >= alpha(u, v) for the ring loading constant C_6.61 "
            "(known: 11/10 <= C_6.61 <= 19/14).\n"
            f"A construction is either a list of m pairs [u_i, v_i] of floats (2 <= m <= {MAX_M}; each coordinate is "
            "rounded down to a multiple of 2^-32 before scoring) or an exact rational instance {\"den\": D, \"u\": "
            "[integers], \"v\": [integers]} meaning u_i = u[i]/D (D <= 2^40). alpha is computed exactly over all 2^m "
            "choices and reported rounded down.")

    def baseline(self) -> dict:
        return {"den": 2, "u": [1, 1, 1], "v": [1, 1, 1]}           # u = v = 1/2, m = 3: alpha = 1/2

    def seed_program(self) -> str:
        return (Path(__file__).resolve().parent / "seeds" / "ring_loading_local.py").read_text()

    def evaluate(self, construction) -> Score:
        norm = normalise(construction)
        if isinstance(norm, str):
            return Score.invalid(norm)
        den, U, V = norm
        exact, z = alpha_exact(U, V, den)
        return Score(True, floor_fraction_to_float(exact),
                     detail={"m": len(U), "alpha": f"{exact.numerator}/{exact.denominator}", "argmin_z": z})


__all__ = ["RingLoading661", "alpha_exact", "alpha_brute", "normalise"]
