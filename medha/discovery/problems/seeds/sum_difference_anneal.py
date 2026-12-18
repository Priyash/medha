"""Seed program for problem 6.42 (more sums than differences): simulated annealing with incremental sum/difference counts.

Used as TEXT (SumDifference642.seed_program): it must run alone inside medha.core.runner (numpy, math, time only), return
within budget_s, and return a valid construction (a list of distinct ints) even for a tiny budget.

State: the set A inside a fixed window [lo, hi]; rs[t] = #ordered pairs (a, b) in A^2 with a + b = t, rd[t] the same for
a - b. Adding or removing one element changes O(|A|) entries, and |A+A|, |A-A| are the numbers of non-zero entries,
kept up to date. Moves: add an empty cell, remove an element, or move an element (remove + add). The score
log(|A+A|/|A|) / log(|A-A|/|A|) is maximised by annealing with a geometric temperature schedule and restarts from the
best set found.
"""

import math
import time

import numpy as np


def search(best, budget_s, seed):
    t_end = time.time() + 0.85 * budget_s
    rng = np.random.default_rng(seed)
    start = sorted(set(int(x) for x in best)) if best and len(best) >= 2 else list(range(10))
    span = start[-1] - start[0]
    pad = max(100, span // 2)
    lo, hi = start[0] - pad, start[-1] + pad
    width = hi - lo + 1

    def build(elems):
        e = np.array(sorted(elems), dtype=np.int64) - lo
        inset = np.zeros(width, dtype=bool)
        inset[e] = True
        rs = np.zeros(2 * width - 1, dtype=np.int64)
        rd = np.zeros(2 * width - 1, dtype=np.int64)
        np.add.at(rs, (e[:, None] + e[None, :]).ravel(), 1)
        np.add.at(rd, (e[:, None] - e[None, :]).ravel() + width - 1, 1)
        return inset, rs, rd, int((rs > 0).sum()), int((rd > 0).sum())

    def score(n, s, d):
        if n < 2:
            return -1.0
        return math.log(s / n) / math.log(d / n)

    inset, rs, rd, ns, nd = build(start)
    elems = [x - lo for x in start]
    pos = {x: i for i, x in enumerate(elems)}
    cur = score(len(elems), ns, nd)
    best_val, best_set = cur, list(elems)

    def add(x):
        nonlocal ns, nd
        e = np.array(elems, dtype=np.int64)
        i_s = x + e
        ns += int((rs[i_s] == 0).sum()) + (1 if rs[2 * x] == 0 else 0)
        rs[i_s] += 2
        rs[2 * x] += 1
        i1 = x - e + width - 1
        i2 = e - x + width - 1
        nd += int((rd[i1] == 0).sum()) + int((rd[i2] == 0).sum())
        rd[i1] += 1
        rd[i2] += 1
        rd[width - 1] += 1
        pos[x] = len(elems)
        elems.append(x)
        inset[x] = True

    def remove(x):
        nonlocal ns, nd
        i = pos.pop(x)
        last = elems.pop()
        if last != x:
            elems[i] = last
            pos[last] = i
        inset[x] = False
        e = np.array(elems, dtype=np.int64)
        i_s = x + e
        rs[i_s] -= 2
        rs[2 * x] -= 1
        ns -= int((rs[i_s] == 0).sum()) + (1 if rs[2 * x] == 0 else 0)
        i1 = x - e + width - 1
        i2 = e - x + width - 1
        rd[i1] -= 1
        rd[i2] -= 1
        rd[width - 1] -= 1
        nd -= int((rd[i1] == 0).sum()) + int((rd[i2] == 0).sum())

    def empty_cell():
        for _ in range(50):
            y = int(rng.integers(0, width))
            if not inset[y]:
                return y
        return -1

    temp0, steps = 1e-4, 0
    temp = temp0
    while time.time() < t_end:
        for _ in range(200):
            steps += 1
            r = rng.random()
            if r < 0.4 or len(elems) <= 3:                       # add
                y = empty_cell()
                if y < 0:
                    continue
                add(y)
                new = score(len(elems), ns, nd)
                if new >= cur or rng.random() < math.exp((new - cur) / temp):
                    cur = new
                else:
                    remove(y)
            elif r < 0.7:                                        # remove
                x = elems[int(rng.integers(0, len(elems)))]
                remove(x)
                new = score(len(elems), ns, nd)
                if new >= cur or rng.random() < math.exp((new - cur) / temp):
                    cur = new
                else:
                    add(x)
            else:                                                # move one element
                x = elems[int(rng.integers(0, len(elems)))]
                y = empty_cell()
                if y < 0:
                    continue
                remove(x)
                add(y)
                new = score(len(elems), ns, nd)
                if new >= cur or rng.random() < math.exp((new - cur) / temp):
                    cur = new
                else:
                    remove(y)
                    add(x)
            if cur > best_val:
                best_val, best_set = cur, list(elems)
        temp *= 0.97
        if temp < 1e-6:                                          # restart from the best set, hot again
            temp = temp0
            inset, rs, rd, ns, nd = build([x + lo for x in best_set])
            elems[:] = list(best_set)
            pos.clear()
            pos.update({x: i for i, x in enumerate(elems)})
            cur = best_val
    return sorted(int(x + lo) for x in best_set)
