"""FIXED local-search engine for problem 6.60 (no five points of the grid on a common sphere or plane). Not editable.

The program evaluated for problem 6.60p is this engine followed by a POLICY block (between EVOLVE-BLOCK markers), which
defines propose_move(state, rng) and optionally accept(move, delta, state, rng) and init(state, rng). Every arm of the
experiment runs this same engine; only the policy differs, so any difference in results is the policy's.

Exact bookkeeping. Cells are integers c = x*n*n + y*n + z. For four points T of S the sphere or plane through them is
an integer linear form K . (x, y, z, x^2+y^2+z^2) = e (the cofactors of the lifted 4x4 matrix; K = 0 when T lies on one
circle or line, and then every cell is on "it"). For every stored 4-subset the engine keeps the cells on its sphere
(found exactly: for each (x, y) the equation is an integer quadratic in z, solved with an exact integer square root),
the 4-subset's own points excluded. block[c] = the number of 4-subsets of S that pass through c (and do not contain c):
for c outside S, the number of degenerate 5-subsets that adding c creates; for c in S, the number of degenerate
5-subsets that contain c. violations = sum of block over S / 5. Adding a point computes the spheres of its new
4-subsets; removing one subtracts its stored 4-subsets (no recomputation), so remove and undo are cheap.
pair[p][c] = the number of stored 4-subsets that contain p and pass through c, kept incrementally the same way, so every
swap delta is block[c] - block[p] - pair[p][c], read in O(cells) with no scan of the stored 4-subsets.
blocks_if_added(c) finds the spheres through c and three points of S exactly (as an add would, without changing S) and
is cached until S changes. Integers stay below 2^53 (float64-exact; the square test is redone in int64) for n <= 24.

Budgets. search(best, budget_s, seed) runs until the time budget is spent. If best is a dict with a positive integer
"max_steps" (the graded benchmark passes one), the driver also stops after that many policy calls, and the time budget
is only a safety cap; under a step budget state.elapsed(), state.time_left() and state.best_time run on the STEP clock
(the share of the step budget used, times the time budget), so a run with a given seed is the same whatever the speed
of the machine (as long as the safety cap is not reached: stats "time_capped" says if it was).
"""

import itertools
import time

import numpy as np

_N = 12
_BIG = 1 << 40


class State:
    """The point set S and its exact conflict counts. A policy only reads it; the driver changes it."""

    def __init__(self, n, t0, t_end, max_steps=0):
        if not 3 <= n <= 24:
            raise ValueError("the engine's exact arithmetic is checked for 3 <= n <= 24")
        g = np.arange(n, dtype=np.int64)
        X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
        self.n, self.ncell = n, n ** 3
        self._xyz = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
        self._lift = np.column_stack([self._xyz, (self._xyz * self._xyz).sum(1)])
        gx, gy = np.meshgrid(g, g, indexing="ij")
        self._gx, self._gy = gx.ravel(), gy.ravel()
        self._g, self._g2 = g, g * g
        self._block = np.zeros(self.ncell, dtype=np.int64)
        self._in = np.zeros(self.ncell, dtype=bool)
        self._last = np.full(self.ncell, -(10 ** 9), dtype=np.int64)
        self._S = []
        self._Q = np.zeros((0, 4), dtype=np.int64)          # stored 4-subsets (cells)
        self._hr = np.zeros(0, dtype=np.int64)              # hit -> row of _Q
        self._hc = np.zeros(0, dtype=np.int64)              # hit -> cell
        self._tri = {}
        self._v = 0
        self._t0, self._t_end = t0, t_end
        self._max_steps = max(0, int(max_steps or 0))                 # 0: the time budget alone
        self.max_size = 4 * n + 8
        self._slot = np.full(self.ncell, -1, dtype=np.int64)          # point -> its row of _pair
        self._free_slots = list(range(self.max_size, -1, -1))         # the last row of _pair stays zero
        self._pair = np.zeros((self.max_size + 2, self.ncell), dtype=np.int64)
        self._gain = {}                                                # blocks_if_added cache (cleared on change)
        self.step = 0                 # proposals so far
        self.accepted = 0             # moves applied
        self.bad_moves = 0            # malformed or impossible moves (ignored)
        self.resets = 0
        self.best_size, self.best_step, self.best_time = 0, 0, 0.0
        self._best = []
        self.memory = {}              # the policy's own storage across calls

    # ------------------------------------------------------------------ read-only helpers for policies
    @property
    def size(self):
        return len(self._S)

    @property
    def violations(self):
        """The number of 5-subsets of S on a common sphere or plane (0: S is valid)."""
        return self._v

    @property
    def since_best(self):
        return self.step - self.best_step

    @property
    def block(self):
        return self._ro(self._block)

    @property
    def in_set(self):
        return self._ro(self._in)

    @property
    def coords(self):
        return self._ro(self._xyz)

    @property
    def last_changed(self):
        """For every cell, the step at which it was last added or removed (a large negative number: never)."""
        return self._ro(self._last)

    @staticmethod
    def _ro(a):
        v = a.view()
        v.flags.writeable = False
        return v

    def points(self):
        return np.array(self._S, dtype=np.int64)

    def best_points(self):
        return np.array(self._best, dtype=np.int64)

    def conflicts(self):
        """For each point of points() (same order), the number of degenerate 5-subsets containing it."""
        return self._block[self.points()] if self._S else np.zeros(0, dtype=np.int64)

    def free_cells(self):
        """Cells outside S whose addition creates no degenerate 5-subset."""
        return np.flatnonzero((self._block == 0) & ~self._in)

    def add_delta(self, c):
        return int(self._block[c])

    def remove_delta(self, p):
        return -int(self._block[p])

    def swap_deltas(self, p):
        """For every cell c, the change in violations if p (a point of S) is removed and c added (_BIG for c in S)."""
        d = self._block - self._pair[self._slot[p]] - self._block[p]
        d[self._in] = _BIG
        return d

    def swap_delta(self, p, c):
        return int(self._block[c] - self._block[p] - self._pair[self._slot[p], c])

    def swap_matrix(self):
        """(points(), D) with D[i, c] = the delta of ("swap", points()[i], c) for every cell c (_BIG for c in S)."""
        pts = self.points()
        if not len(pts):
            return pts, np.zeros((0, self.ncell), dtype=np.int64)
        D = self._block[None, :] - self._pair[self._slot[pts]] - self._block[pts][:, None]
        D[:, self._in] = _BIG
        return pts, D

    def blocks_if_added(self, c):
        """The free cells (outside S, block 0, not c) that adding cell c (outside S) would block: those on a sphere or
        plane through c and three points of S. Exact; cached until S changes (a first call costs about one add)."""
        c = int(c)
        got = self._gain.get(c)
        if got is None:
            if len(self._S) < 3 or self._in[c]:
                got = np.zeros(0, dtype=np.int64)
            else:
                P = np.array(self._S, dtype=np.int64)
                K, e = self._spheres(c, P, self._triples(len(P)))
                cells = np.unique(self._hits(K, e)[1])
                got = cells[(self._block[cells] == 0) & ~self._in[cells] & (cells != c)]
            got.flags.writeable = False
            self._gain[c] = got
        return got

    def block_gain(self, c):
        """How many currently free cells adding c would block (len(blocks_if_added(c)))."""
        return len(self.blocks_if_added(c))

    def blockers(self, c):
        """The 4-subsets of S (rows of 4 cells) whose sphere or plane passes through cell c."""
        return self._Q[self._hr[self._hc == c]].copy()

    def xyz(self, c):
        return tuple(int(v) for v in self._xyz[c])

    def cell(self, x, y, z):
        return (int(x) * self.n + int(y)) * self.n + int(z)

    def elapsed(self):
        """Seconds since the start (under a step budget: the step clock, see the module docstring)."""
        if self._max_steps:
            return (self._t_end - self._t0) * min(1.0, self.step / self._max_steps)
        return time.time() - self._t0

    def time_left(self):
        if self._max_steps:
            return (self._t_end - self._t0) - self.elapsed()
        return self._t_end - time.time()

    def _running(self):
        """The driver's test: time left (the safety cap) and, under a step budget, steps left."""
        return time.time() < self._t_end and (not self._max_steps or self.step < self._max_steps)

    # ------------------------------------------------------------------ exact incremental core (driver only)
    def _triples(self, m):
        t = self._tri.get(m)
        if t is None:
            t = np.fromiter(itertools.chain.from_iterable(itertools.combinations(range(m), 3)), dtype=np.int64)
            t = self._tri[m] = t.reshape(-1, 3)
        return t

    def _hits(self, K, e):
        """(row, cell) for every cell on the zero set of K . lift(cell) = e[row], exactly. For each (x, y) this is
        d z^2 + c z + r = 0 with r = a x + b y + d (x^2 + y^2) - e, so the discriminant c^2 - 4 d r is an outer
        difference of an x-part and a y-part (one full-size operation)."""
        n, g, g2 = self.n, self._g, self._g2
        a, b, c, d = K[:, 0], K[:, 1], K[:, 2], K[:, 3]
        rows_l, xy_l, z_l = [], [], []
        quad = d != 0
        if quad.any():                                                      # spheres: two roots at most
            iq = np.flatnonzero(quad)
            aq, bq, cq, dq, eq = a[iq, None], b[iq, None], c[iq, None], d[iq, None], e[iq, None]
            A1 = cq * cq - 4 * dq * (aq * g + dq * g2 - eq)                 # (Rq, n): x-part
            B1 = 4 * dq * (bq * g + dq * g2)                                # (Rq, n): y-part
            disc = (A1.astype(np.float64)[:, :, None] - B1.astype(np.float64)[:, None, :]).ravel()
            with np.errstate(invalid="ignore"):                             # negative: nan, never a square
                s = np.sqrt(disc)
            f = np.flatnonzero(s == np.floor(s))       # exact squares (float64 is exact below 2^53), checked below
            s = s[f].astype(np.int64)
            ri, gi = f // (n * n), f % (n * n)
            ok = s * s == A1[ri, gi // n] - B1[ri, gi % n]                  # the same test in exact integers
            ri, gi, s = ri[ok], gi[ok], s[ok]
            cv, den = cq[ri, 0], 2 * dq[ri, 0]
            for sign in (1, -1):
                num = sign * s - cv
                keep = (num % den == 0) if sign == 1 else ((num % den == 0) & (s != 0))
                z = num[keep] // den[keep]
                inr = (z >= 0) & (z < n)
                rows_l.append(iq[ri[keep][inr]])
                xy_l.append(gi[keep][inr])
                z_l.append(z[inr])
        lin = ~quad
        if lin.any():                                                       # planes (and K = 0: everything)
            il = np.flatnonzero(lin)
            cl = c[il, None]
            rl = a[il, None] * self._gx + b[il, None] * self._gy - e[il, None]
            ri, gi = np.nonzero((cl != 0) & (rl % np.where(cl == 0, 1, cl) == 0))
            z = -rl[ri, gi] // cl[ri, 0]
            inr = (z >= 0) & (z < n)
            rows_l.append(il[ri[inr]])
            xy_l.append(gi[inr])
            z_l.append(z[inr])
            ri, gi = np.nonzero((cl == 0) & (rl == 0))                     # vertical planes: every z
            if ri.size:
                rows_l.append(np.repeat(il[ri], n))
                xy_l.append(np.repeat(gi, n))
                z_l.append(np.tile(np.arange(n, dtype=np.int64), ri.size))
        if not rows_l:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
        rows = np.concatenate(rows_l)
        cells = np.concatenate(xy_l) * n + np.concatenate(z_l)
        return rows, cells

    def _spheres(self, q, P, tri):
        """(K, e) of the sphere or plane K . lift = e through q and each triple of points P[tri] (exact integers)."""
        L = self._lift[P] - self._lift[q]
        A, B, C = L[tri[:, 0]], L[tri[:, 1]], L[tri[:, 2]]

        def det3(i, j, k):
            return (A[:, i] * (B[:, j] * C[:, k] - B[:, k] * C[:, j])
                    - A[:, j] * (B[:, i] * C[:, k] - B[:, k] * C[:, i])
                    + A[:, k] * (B[:, i] * C[:, j] - B[:, j] * C[:, i]))

        K = np.column_stack([det3(1, 2, 3), -det3(0, 2, 3), det3(0, 1, 3), -det3(0, 1, 2)])
        return K, K @ self._lift[q]

    def _pair_update(self, Q, hr, hc, sign):
        """pair[p][c] += sign for every hit (row hr of the 4-subsets Q, cell hc) and each of the row's 4 points p."""
        if len(hc):
            idx = self._slot[Q[hr]] * self.ncell + hc[:, None]
            flat = self._pair.reshape(-1)
            flat += sign * np.bincount(idx.ravel(), minlength=flat.size)

    def _add(self, q):
        self._gain.clear()
        self._slot[q] = self._free_slots.pop()
        m = len(self._S)
        if m >= 3:
            P = np.array(self._S, dtype=np.int64)
            tri = self._triples(m)
            K, e = self._spheres(q, P, tri)
            quads = np.column_stack([np.full(len(tri), q, dtype=np.int64), P[tri]])
            rows, cells = self._hits(K, e)
            own = (quads[rows] == cells[:, None]).any(1)
            rows, cells = rows[~own], cells[~own]
            self._block += np.bincount(cells, minlength=self.ncell)
            self._pair_update(quads, rows, cells, 1)
            self._hr = np.concatenate([self._hr, rows + len(self._Q)])
            self._hc = np.concatenate([self._hc, cells])
            self._Q = np.concatenate([self._Q, quads])
        self._v += int(self._block[q])
        self._S.append(q)
        self._in[q] = True

    def _remove(self, p):
        """Remove p; returns what _restore needs to undo it exactly."""
        self._gain.clear()
        rows = (self._Q == p).any(1)
        hm = rows[self._hr]
        local = np.cumsum(rows) - 1
        stash = (self._Q[rows], local[self._hr[hm]], self._hc[hm])
        self._block -= np.bincount(stash[2], minlength=self.ncell)
        self._pair_update(*stash, -1)
        self._free_slots.append(int(self._slot[p]))
        self._slot[p] = -1
        keep = ~rows
        self._hr = (np.cumsum(keep) - 1)[self._hr[~hm]]
        self._hc = self._hc[~hm]
        self._Q = self._Q[keep]
        self._S.remove(p)
        self._in[p] = False
        self._v -= int(self._block[p])
        return stash

    def _restore(self, p, stash):
        self._gain.clear()
        self._slot[p] = self._free_slots.pop()
        Q, hr, hc = stash
        self._block += np.bincount(hc, minlength=self.ncell)
        self._pair_update(Q, hr, hc, 1)
        self._hr = np.concatenate([self._hr, hr + len(self._Q)])
        self._hc = np.concatenate([self._hc, hc])
        self._Q = np.concatenate([self._Q, Q])
        self._v += int(self._block[p])
        self._S.append(p)
        self._in[p] = True

    def _valid_move(self, mv):
        try:
            kind = mv[0]
            if kind == "add":
                c = int(mv[1])
                return 0 <= c < self.ncell and not self._in[c] and len(self._S) < self.max_size
            if kind == "remove":
                p = int(mv[1])
                return 0 <= p < self.ncell and bool(self._in[p])
            if kind == "swap":
                p, c = int(mv[1]), int(mv[2])
                return 0 <= p < self.ncell and 0 <= c < self.ncell and bool(self._in[p]) and not self._in[c]
        except (TypeError, ValueError, IndexError, KeyError):
            return False
        return False

    def _do(self, mv):
        """Apply one elementary move; returns its undo record."""
        kind = mv[0]
        if kind == "add":
            c = int(mv[1])
            self._add(c)
            self._last[c] = self.step
            return ("add", c, None)
        p = int(mv[1])
        stash = self._remove(p)
        self._last[p] = self.step
        if kind == "remove":
            return ("remove", p, stash)
        c = int(mv[2])
        self._add(c)
        self._last[c] = self.step
        return ("swap", p, stash, c)

    def _undo(self, rec):
        if rec[0] in ("add", "swap"):
            self._remove(rec[-1] if rec[0] == "swap" else rec[1])
        if rec[0] in ("remove", "swap"):
            self._restore(rec[1], rec[2])

    def _delta(self, mv):
        kind = mv[0]
        if kind == "add":
            return self.add_delta(int(mv[1]))
        if kind == "remove":
            return self.remove_delta(int(mv[1]))
        return self.swap_delta(int(mv[1]), int(mv[2]))

    def _reset(self):
        target = set(self._best)
        for p in [p for p in self._S if p not in target]:
            self._remove(p)
        for c in self._best:
            if not self._in[c]:
                self._add(c)
        self.resets += 1

    def _apply(self, move, accept, rng):
        self.step += 1
        if move is None:
            return
        if isinstance(move, list):                                         # compound: one decision on the total
            before, recs, last = self._v, [], self._last.copy()
            for m in move:
                if not self._valid_move(m):
                    break
                recs.append(self._do(m))
            ok = bool(move) and len(recs) == len(move)
            if not ok:
                self.bad_moves += 1
            delta = self._v - before
            if not ok or not (delta <= 0 if accept is None else accept(move, delta, self, rng)):
                for rec in reversed(recs):
                    self._undo(rec)
                self._last = last
                return
        elif isinstance(move, tuple) and move and move[0] == "reset":
            self._reset()
        elif self._valid_move(move):
            delta = self._delta(move)
            if not (delta <= 0 if accept is None else accept(move, delta, self, rng)):
                return
            self._do(move)
        else:
            self.bad_moves += 1
            return
        self.accepted += 1
        if self._v == 0 and len(self._S) > self.best_size:
            self._best, self.best_size = list(self._S), len(self._S)
            self.best_step, self.best_time = self.step, self.elapsed()

    def _load(self, best):
        pts = best.get("construction", []) if isinstance(best, dict) else (best or [])
        for p in pts:
            try:
                x, y, z = (int(v) for v in p)
            except (TypeError, ValueError):
                continue
            if 0 <= x < self.n and 0 <= y < self.n and 0 <= z < self.n:
                c = self.cell(x, y, z)
                if not self._in[c] and self._block[c] == 0 and len(self._S) < self.max_size:
                    self._add(c)
        self._best, self.best_size = list(self._S), len(self._S)

    def _result(self):
        secs = max(1e-9, time.time() - self._t0)                     # wall time (moves_per_s is a real rate)
        stats = {"moves": self.step, "moves_per_s": round(self.step / secs, 1),
                 "accept_share": round(self.accepted / max(1, self.step), 4), "best_at_move": self.best_step,
                 "best_at_s": round(self.best_time, 2), "final_size": len(self._S), "final_violations": self._v,
                 "bad_moves": self.bad_moves, "resets": self.resets}
        if self._max_steps:
            stats.update(max_steps=self._max_steps, time_capped=int(self.step < self._max_steps))
        return {"construction": [list(self.xyz(c)) for c in self._best], "stats": stats}


# ---------------------------------------------------------------------- safe helpers for policies (read-only, optional)
# Plain functions a policy may call; they never change S. They exist to make the crashes small models write avoidable
# (an index out of bounds, a per-point mask applied to per-cell arrays, a flat argmin used as a 2-D index).
def bounded(i, size):
    """int(i) clipped into 0 .. size - 1: an index that cannot go out of bounds (size >= 1)."""
    return min(max(int(i), 0), max(int(size), 1) - 1)


def cell_mask(state, cells=()):
    """A new writable bool array over all cells (length state.ncell), True at the given cells (out-of-range cells are
    ignored). Per-cell arrays have length state.ncell; per-point arrays (points(), conflicts()) have length state.size."""
    if isinstance(cells, np.ndarray) and cells.dtype == bool and cells.shape == (state.ncell,):
        return cells.copy()
    m = np.zeros(state.ncell, dtype=bool)
    idx = np.asarray(list(cells) if isinstance(cells, (set, frozenset)) else cells, dtype=np.int64).ravel()
    m[idx[(idx >= 0) & (idx < state.ncell)]] = True
    return m


def random_point(state, rng):
    """A random point of S (an int), or None when S is empty."""
    pts = state.points()
    return int(pts[rng.integers(len(pts))]) if len(pts) else None


def random_free_cell(state, rng, avoid=None):
    """A random cell outside S whose addition creates no violation and that is not in `avoid` (a cell mask or a sequence
    of cells), or None when there is none."""
    cells = state.free_cells()
    if avoid is not None and len(cells):
        cells = cells[~cell_mask(state, avoid)[cells]]
    return int(cells[rng.integers(len(cells))]) if len(cells) else None


def pick_min(values, rng):
    """The position of a random smallest finite entry: an int for a 1-D array, a tuple (i, j) for a 2-D array (for
    swap_matrix()'s D: i is a row of points(), j a cell); None when no entry is finite."""
    a = np.asarray(values, dtype=np.float64)
    ok = np.isfinite(a)
    if a.size == 0 or not ok.any():
        return None
    hits = np.argwhere(ok & (a == a[ok].min()))
    k = hits[int(rng.integers(len(hits)))]
    return int(k[0]) if a.ndim == 1 else tuple(int(v) for v in k)


def best_swap(state, rng, avoid=None):
    """("swap", p, c) with the least delta over the conflicting points p of S and the cells c outside S, neither in
    `avoid` (a cell mask or a sequence of cells), ties broken at random; None when there is no such swap."""
    pts, D = state.swap_matrix()
    if not len(pts):
        return None
    bad = cell_mask(state, () if avoid is None else avoid)
    D = D.astype(np.float64)
    D[:, bad | state.in_set] = np.inf
    D[(state.conflicts() == 0) | bad[pts]] = np.inf
    k = pick_min(D, rng)
    return None if k is None else ("swap", int(pts[k[0]]), int(k[1]))


def _step_budget(best):
    """The step budget carried by the start (best["max_steps"], a positive integer), or 0 (none)."""
    k = best.get("max_steps") if isinstance(best, dict) else None
    return k if isinstance(k, int) and not isinstance(k, bool) and k > 0 else 0


def search(best, budget_s, seed):
    t0 = time.time()
    st = State(_N, t0, t0 + 0.9 * budget_s - 0.05, _step_budget(best))
    rng = np.random.default_rng(seed)
    st._load(best)
    policy = globals()
    accept, init = policy.get("accept"), policy.get("init")
    if init is not None:
        init(st, rng)
    propose = policy["propose_move"]
    while st._running():
        st._apply(propose(st, rng), accept, rng)
    return st._result()
