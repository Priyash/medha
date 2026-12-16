"""No-LLM search for Problem 6.59: a large subset of the n x n grid with no isosceles triangle (no three distinct points
a, b, c with |ab| = |bc|, flat triangles included).

Tabu search at a fixed target size k on the number V of violations (apex, base pair) with exact incremental counts:
for every candidate cell p the engine keeps A(p) = the violations that adding p would create, updated in O(k * C)
numpy work per added or removed point. A move removes the member with the largest removal gain (or a random conflicting
one) and adds the non-tabu cell (or symmetry orbit) with the smallest exact add cost. V = 0 at size k is a solution;
the search then raises k.

Two modes, following the paper's advice (L3451-3454: near four-fold symmetry, points near the edges):
  point   single cells; starts from the published set and looks for |S| = k (165 for n = 100)
  orbit   orbits of the reflections x -> ox - x, y -> oy - y (four cells each); keeps S exactly four-fold symmetric

usage: search_659.py OUT.json --mode point --k 165 --minutes 10 --seed 0 [--band 30] [--init FILE]
Every solution is re-verified by the exact scorer (medha.discovery.problems.isosceles_grid) before it is written.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from medha.discovery.problems.isosceles_grid import IsoscelesGrid659, violations  # noqa: E402

PUBLISHED = ROOT / "data" / "constructions" / "6.59_alphaevolve_published.json"


class Engine:
    """S (a set of candidate cells) with exact violation counts and exact add costs for every cell."""

    def __init__(self, xy: np.ndarray, n: int, kmax: int):
        self.X, self.Y = xy[:, 0].astype(np.int32), xy[:, 1].astype(np.int32)
        self.C = len(xy)
        self.dmax = 2 * (n - 1) ** 2
        self.Dsl = np.zeros((kmax, self.C), np.int32)        # slot -> squared distances to every cell
        self.cnt = np.zeros((kmax, self.dmax + 1), np.int32)  # slot -> histogram of distances to the other members
        self.apex = np.zeros(kmax, np.int64)                 # slot -> violations with that member as apex
        self.mem: list[int] = []                             # slot -> cell
        self.inS = np.zeros(self.C, bool)
        self.A = np.zeros(self.C, np.int64)
        self.V = 0

    def row(self, c: int) -> np.ndarray:
        return (self.X - self.X[c]) ** 2 + (self.Y - self.Y[c]) ** 2

    def add(self, c: int) -> None:
        k, r = len(self.mem), self.row(c)
        self.V += int(self.A[c])
        if k:
            D = self.Dsl[:k]
            dm = D[:, c]
            ar = np.arange(k)
            self.A += np.count_nonzero(D == dm[:, None], axis=0)
            self.A += np.count_nonzero(D == r[None, :], axis=0)
            cn = np.bincount(dm, minlength=self.dmax + 1).astype(np.int32)
            self.A += cn[r]
            self.apex[:k] += self.cnt[ar, dm]
            self.cnt[ar, dm] += 1
            self.apex[k] = int((cn.astype(np.int64) * (cn - 1) // 2).sum())
        else:
            cn = np.zeros(self.dmax + 1, np.int32)
            self.apex[k] = 0
        self.cnt[k], self.Dsl[k] = cn, r
        self.mem.append(c)
        self.inS[c] = True

    def _swap(self, i: int, j: int) -> None:
        if i == j:
            return
        for arr in (self.Dsl, self.cnt, self.apex):
            tmp = arr[i].copy()
            arr[i] = arr[j]
            arr[j] = tmp
        self.mem[i], self.mem[j] = self.mem[j], self.mem[i]

    def remove(self, slot: int) -> int:
        k = len(self.mem)
        self._swap(slot, k - 1)
        s, c = k - 1, self.mem[k - 1]
        r = self.Dsl[s]
        D = self.Dsl[:s]
        dm = D[:, c]
        ar = np.arange(s)
        self.cnt[ar, dm] -= 1
        self.apex[:s] -= self.cnt[ar, dm]
        self.A -= np.count_nonzero(D == dm[:, None], axis=0)
        self.A -= self.cnt[s][r]
        self.A -= np.count_nonzero(D == r[None, :], axis=0)
        self.mem.pop()
        self.inS[c] = False
        self.V -= int(self.A[c])
        return c

    def removal_gain(self) -> np.ndarray:
        """Per member: the violations it takes part in (as apex or in the base)."""
        k = len(self.mem)
        M = np.array(self.mem)
        Dmm = self.Dsl[:k][:, M]
        G = self.cnt[np.arange(k)[:, None], Dmm] - 1        # G[j, i]: bases {i, r} at apex j
        np.fill_diagonal(G, 0)
        return self.apex[:k] + G.sum(0)

    def slot_of(self, c: int) -> int:
        return self.mem.index(c)


def verify(points, n: int) -> bool:
    s = IsoscelesGrid659(n).evaluate([list(map(int, p)) for p in points])
    return s.valid and s.value == len(points)


def run(args) -> None:
    rng = np.random.default_rng(args.seed)
    n = args.n
    init = json.loads(Path(args.init).read_text()) if args.init else json.loads(PUBLISHED.read_text())
    init_pts = [tuple(p) for p in (init["points"] if "points" in init else init[f"n{n}"]["points"])]
    xs, ys = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    allxy = np.stack([xs.ravel(), ys.ravel()], 1)
    edge = np.minimum(np.minimum(allxy[:, 0], n - 1 - allxy[:, 0]), np.minimum(allxy[:, 1], n - 1 - allxy[:, 1]))
    keep = edge <= args.band if args.band >= 0 else np.ones(len(allxy), bool)
    keep |= np.array([(int(x), int(y)) in set(init_pts) for x, y in allxy])
    xy = allxy[keep]
    index = {(int(x), int(y)): i for i, (x, y) in enumerate(xy)}
    ox, oy = args.ox if args.ox else n - 1, args.oy if args.oy else n - 1

    orbit_mode = args.mode == "orbit"
    if orbit_mode:
        orbs, seen = [], set()
        for (x, y), i in index.items():
            cells = {(x, y), (ox - x, y), (x, oy - y), (ox - x, oy - y)}
            if len(cells) != 4 or any(c not in index for c in cells):
                continue
            key = min(cells)
            if key in seen:
                continue
            seen.add(key)
            orbs.append(sorted(index[c] for c in cells))
        U = np.array(orbs)                                    # orbit -> its 4 cells
        unit_of = -np.ones(len(xy), int)
        for u, cs in enumerate(orbs):
            unit_of[cs] = u
        units = [list(cs) for cs in orbs]
        internal = np.zeros(len(U), np.int64)                 # violations inside one orbit (apex and base in it)
        for u, cs in enumerate(orbs):
            P = xy[cs]
            D4 = ((P[:, None] - P[None]) ** 2).sum(-1)
            for j in range(4):
                v = np.delete(D4[j], j)
                _, cc = np.unique(v, return_counts=True)
                internal[u] = internal[u] + int((cc * (cc - 1) // 2).sum())
        pair_d = np.stack([((xy[U[:, j]] - xy[U[:, l]]) ** 2).sum(1) for j in range(4) for l in range(4)], 1)
        k_units = args.k // 4
    else:
        units = [[i] for i in range(len(xy))]
        unit_of = np.arange(len(xy))
        k_units = args.k

    eng = Engine(xy, n, kmax=4 * (k_units + 2) if orbit_mode else k_units + 2)
    members: list[int] = []                                   # units in S
    member_set: set[int] = set()
    start_units = []
    for p in init_pts:
        u = int(unit_of[index[p]])
        if u >= 0 and u not in start_units:
            start_units.append(u)
    for u in start_units:
        if orbit_mode and not all((int(xy[c][0]), int(xy[c][1])) in set(init_pts) for c in units[u]):
            continue
        for c in units[u]:
            eng.add(c)
        members.append(u)
        member_set.add(u)
    print(f"start: {len(eng.mem)} points, V = {eng.V}, candidates {len(xy)} cells, {len(units)} units", flush=True)

    def add_costs() -> np.ndarray:
        if not orbit_mode:
            return eng.A.astype(np.float64)
        k = len(eng.mem)
        D = eng.Dsl[:k]
        G = [D[:, U[:, j]] for j in range(4)]               # k x units
        cost = sum(eng.A[U[:, j]] for j in range(4)).astype(np.int64) + internal
        for j in range(4):
            for l in range(4):
                if j < l:
                    cost += np.count_nonzero(G[j] == G[l], axis=0)
                if j != l:
                    cost += np.count_nonzero(G[j] == pair_d[:, 4 * j + l][None, :], axis=0)
        return cost.astype(np.float64)

    def add_unit(u: int) -> None:
        for c in units[u]:
            eng.add(c)
        members.append(u)
        member_set.add(u)

    def remove_unit(u: int) -> None:
        for c in units[u]:
            eng.remove(eng.slot_of(c))
        members.remove(u)
        member_set.discard(u)

    def best_add(tabu_until: np.ndarray, it: int, best_v: int) -> int:
        cost = add_costs()
        cost[list(member_set)] = np.inf
        cost += rng.random(len(cost)) * 0.5                   # random tie-break
        ok = tabu_until <= it
        aspire = eng.V + np.floor(cost) < best_v
        cost[~(ok | aspire)] = np.inf
        return int(np.argmin(cost))

    start_units = list(members)
    start_set = set(start_units)
    tabu_add = np.zeros(len(units), np.int64)                 # unit -> iteration it may be added again
    tabu_rm = {}
    found, best_size = [], len(eng.mem)
    while len(members) < k_units:
        add_unit(best_add(tabu_add, 0, -1))
    t0, it, best_v, last_imp = time.time(), 0, eng.V, 0
    print(f"size {len(eng.mem)}: V = {eng.V}", flush=True)
    while time.time() - t0 < args.minutes * 60:
        it += 1
        if eng.V == 0:
            pts = [tuple(map(int, xy[c])) for c in eng.mem]
            if verify(pts, n):
                best_size = len(pts)
                found = pts
                print(f"[{time.time() - t0:6.0f}s] it {it}: VALID set of {len(pts)} points", flush=True)
                Path(args.out).write_text(json.dumps({"problem": "6.59", "n": n, "size": len(pts),
                                                      "points": sorted(map(list, pts)), "method": str(vars(args))}))
            add_unit(best_add(tabu_add, it, -1))
            best_v, last_imp = eng.V, it
            continue
        gain = eng.removal_gain()
        slot_unit = unit_of[np.array(eng.mem)]
        ug = np.zeros(len(units))
        np.add.at(ug, slot_unit, gain)
        cand = [u for u in members if tabu_rm.get(u, 0) <= it and ug[u] > 0] or [u for u in members if ug[u] > 0]
        if rng.random() < args.walk:
            out = int(rng.choice(cand))
        else:
            g = np.array([ug[u] for u in cand]) + rng.random(len(cand)) * 0.5
            out = cand[int(np.argmax(g))]
        remove_unit(out)
        tabu_add[out] = it + args.tabu + int(rng.integers(0, args.tabu + 1))
        inn = best_add(tabu_add, it, best_v)
        predicted, before = (add_costs()[inn], eng.V) if it <= 50 else (None, None)
        add_unit(inn)
        if predicted is not None:                              # self-check: the add cost is exact
            assert eng.V - before == predicted, (eng.V - before, predicted)
        tabu_rm[inn] = it + max(1, args.tabu // 3)
        if eng.V < best_v:
            best_v, last_imp = eng.V, it
        if it - last_imp > args.restart:                       # kick: replace a few random members greedily
            if args.anchor:                                    # or go back to the start set and grow it again
                for u in [u for u in members if u not in start_set]:
                    remove_unit(u)
                for u in start_units:
                    if u not in member_set:
                        add_unit(u)
                for u in rng.choice(members, size=min(len(members), args.kick), replace=False):
                    remove_unit(int(u))
                while len(members) < k_units:
                    cost = add_costs()
                    cost[list(member_set)] = np.inf
                    add_unit(int(rng.choice(np.argsort(cost)[:20])))
                best_v, last_imp = eng.V, it
                continue
            for u in rng.choice(members, size=min(len(members), args.kick), replace=False):
                remove_unit(int(u))
                tabu_add[int(u)] = it + args.tabu
            while len(members) < k_units:
                add_unit(best_add(tabu_add, it, -1))
            best_v, last_imp = eng.V, it
        if it % 500 == 0:
            print(f"[{time.time() - t0:6.0f}s] it {it}: size {len(eng.mem)} V = {eng.V} (best V {best_v})", flush=True)
    exact_v, _ = violations([tuple(map(int, xy[c])) for c in eng.mem])
    assert exact_v == eng.V, (exact_v, eng.V)               # the incremental counts never drift
    print(f"done: {it} iterations, best valid size {best_size if found else 'none above start'} "
          f"(final V = {eng.V}, recount agrees)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--mode", choices=("point", "orbit"), default="point")
    ap.add_argument("--k", type=int, default=165)
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--band", type=int, default=-1, help="candidate cells within this distance of an edge (-1: all)")
    ap.add_argument("--ox", type=int, default=0)
    ap.add_argument("--oy", type=int, default=0)
    ap.add_argument("--tabu", type=int, default=10)
    ap.add_argument("--walk", type=float, default=0.1)
    ap.add_argument("--restart", type=int, default=3000)
    ap.add_argument("--kick", type=int, default=5)
    ap.add_argument("--init", default="")
    ap.add_argument("--anchor", action="store_true", help="restarts return to the start set (iterated local search)")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
