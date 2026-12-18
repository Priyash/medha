"""Seed program for problem 6.60 (no five points on a sphere or plane in {0..N-1}^3): block-count local search.

Used as TEXT (NoFiveOnSphere660.seed_program, which sets N): it must run alone inside medha.core.runner (numpy, math,
time, itertools only), return within budget_s, and return a valid construction (a list of [x, y, z]) for any budget.

For three points a, b, c of S and a point q, the 5-point determinant det(q, a, b, c, p) is a linear form K . (p - q) in
the lifted coordinates (x, y, z, x^2+y^2+z^2); K is the generalised cross product of a - q, b - q, c - q. All values are
integers below 2^53, so float64 matrix products are exact. block[cell] counts the 4-subsets of S whose sphere or plane
passes through the cell; a cell can be added iff its count is 0. Local search: remove 1-3 random points, re-add random
free cells greedily, keep the result if it is no smaller (plateau moves), and remember the largest set.
"""

import itertools
import math
import time

import numpy as np

N = 12


def search(best, budget_s, seed):
    t_end = time.time() + 0.85 * budget_s
    rng = np.random.default_rng(seed)
    g = np.arange(N)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    cells = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()]).astype(np.int64)
    lifted = np.column_stack([cells, (cells * cells).sum(1)]).astype(np.float64)    # (N^3, 4)
    ncell = len(cells)
    block = np.zeros(ncell, dtype=np.int64)
    in_s = np.zeros(ncell, dtype=bool)
    S = []

    def det3(a, b, c):                                   # rows a, b, c: stacks of 3-vectors
        return (a[:, 0] * (b[:, 1] * c[:, 2] - b[:, 2] * c[:, 1])
                - a[:, 1] * (b[:, 0] * c[:, 2] - b[:, 2] * c[:, 0])
                + a[:, 2] * (b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]))

    def zero_counts(q, others):
        """For every cell, the number of triples of `others` whose sphere/plane with q passes through the cell."""
        m = len(others)
        if m < 3:
            return np.zeros(ncell, dtype=np.int64)
        tri = np.fromiter(itertools.chain.from_iterable(itertools.combinations(range(m), 3)), dtype=np.int64)
        tri = tri.reshape(-1, 3)
        L = lifted[np.array(others)] - lifted[q]          # (m, 4)
        A, B, C = L[tri[:, 0]], L[tri[:, 1]], L[tri[:, 2]]
        K = np.column_stack([
            det3(A[:, [1, 2, 3]], B[:, [1, 2, 3]], C[:, [1, 2, 3]]),
            -det3(A[:, [0, 2, 3]], B[:, [0, 2, 3]], C[:, [0, 2, 3]]),
            det3(A[:, [0, 1, 3]], B[:, [0, 1, 3]], C[:, [0, 1, 3]]),
            -det3(A[:, [0, 1, 2]], B[:, [0, 1, 2]], C[:, [0, 1, 2]]),
        ])
        G = (lifted - lifted[q]).T                        # (4, N^3)
        out = np.zeros(ncell, dtype=np.int64)
        for i in range(0, len(K), 1024):
            out += (K[i:i + 1024] @ G == 0).sum(0)
        return out

    def add(q):
        block[:] += zero_counts(q, S)
        S.append(q)
        in_s[q] = True

    def remove(q):
        S.remove(q)
        in_s[q] = False
        block[:] -= zero_counts(q, S)

    def free_cells():
        return np.flatnonzero((block == 0) & ~in_s)

    # start: the points of `best` that fit, in order, then greedy completion
    for p in best or []:
        try:
            x, y, z = (int(c) for c in p)
        except (TypeError, ValueError):
            continue
        if 0 <= x < N and 0 <= y < N and 0 <= z < N:
            q = x * N * N + y * N + z
            if not in_s[q] and block[q] == 0:
                add(q)
    while True:
        f = free_cells()
        if f.size == 0:
            break
        add(int(rng.choice(f)))
    best_set = list(S)

    while time.time() < t_end:
        before = list(S)
        removed = [S[i] for i in rng.choice(len(S), size=min(len(S), int(rng.integers(1, 4))), replace=False)]
        for q in removed:
            remove(q)
        added = []
        while time.time() < t_end:
            f = free_cells()
            f = f[~np.isin(f, removed)] if rng.random() < 0.5 else f      # sometimes forbid undoing the move
            if f.size == 0:
                break
            q = int(rng.choice(f))
            add(q)
            added.append(q)
        if len(S) > len(best_set):
            best_set = list(S)
        if len(S) < len(before) and rng.random() > 0.02:                    # revert most downhill moves
            for q in added:
                remove(q)
            for q in removed:
                add(q)
    return [[int(q // (N * N)), int(q // N % N), int(q % N)] for q in best_set]
