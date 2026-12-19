# ruff: noqa: F821  -- the fixed part of a composed program: family/priority/init_params/... are supplied by the editable block at compose time
"""Online bin packing, the FIXED part of every program of problem "binpack" (problems/bin_packing.py).

Identical in every run; a proposal changes only the heuristic block that follows it (priority and init_params):

    weibull_items / instance_set   deterministic instances: Weibull(k = 3, scale = 45) sizes rounded and clipped to
                                   [1, CAPACITY], drawn with Python's random.Random (its random() stream is reproducible
                                   across Python versions); TRAIN sets fit parameters, EVAL sets are scored
    pack                           the online simulator: items arrive one at a time; each goes to the OPEN bin that fits
                                   it with the highest priority(item, bins_remaining, params) (ties: the earliest bin);
                                   a new bin opens only when no open bin fits
    fit                            deterministic adaptive coordinate search over params on the TRAIN instances (cost:
                                   total bins, ties broken by the sum of squared loads), budget in cost evaluations
    search(best, budget_s, seed)   init_params(rng) -> fit on the TRAIN set -> pack the EVAL set with the fitted params;
                                   returns the bin of every EVAL item (the problem scores it; a program never scores
                                   itself); a run of budget_s <= SMOKE_S (the evaluator's smoke check) skips the fit
"""

import math
import random
import time

import numpy as np

CAPACITY = 100
TRAIN_SHAPE = (5, 1000)              # (instances, items) of a training set
EVAL_SHAPE = (5, 5000)               # (instances, items) of an evaluation set
SEED_TRAIN = 1000                    # instance j of set s: seed SEED_* + 100 s + j
SEED_EVAL = 2000
EVALS_DEFAULT = 100                  # cost evaluations of the fit (each packs the whole training set)
MAX_PARAMS = 16
SMOKE_S = 3.0                        # a run this short (the evaluator's smoke check) packs with init_params, unfitted


def weibull_items(seed, n, k=3.0, scale=45.0):
    r = random.Random(seed)
    out = []
    for _ in range(n):
        x = scale * (-math.log(1.0 - r.random())) ** (1.0 / k)
        out.append(min(CAPACITY, max(1, int(math.floor(x + 0.5)))))
    return out


def instance_set(base, s, count, n):
    return [weibull_items(base + 100 * s + j, n) for j in range(count)]


def pack(items, priority_fn, params):
    """(assignment, number of bins, remaining capacity of each bin) of the online packing of items."""
    rem = np.zeros(len(items), dtype=np.int64)
    nb = 0
    assign = [0] * len(items)
    for t, item in enumerate(items):
        fit_ = np.flatnonzero(rem[:nb] >= item)
        if fit_.size:
            s = np.asarray(priority_fn(item, rem[fit_], params), dtype=float)
            if s.shape != fit_.shape:
                if s.ndim:
                    raise ValueError(f"priority returned shape {s.shape} for {fit_.size} bins (one score per bin)")
                s = np.full(fit_.shape, float(s))
            b = int(fit_[int(np.argmax(np.where(np.isnan(s), -np.inf, s)))])
        else:
            b = nb
            rem[b] = CAPACITY
            nb += 1
        rem[b] -= item
        assign[t] = b
    return assign, nb, rem[:nb]


def cost(priority_fn, params, sets):
    bins, sq = 0, 0
    for items in sets:
        _, nb, rem = pack(items, priority_fn, params)
        bins += nb
        sq += int(((CAPACITY - rem) ** 2).sum())
    return (bins, -sq)


def fit(priority_fn, p0, sets, evals, deadline, reserve):
    """Adaptive coordinate search from p0: per parameter try +step then -step (step starts at max(|p|, 1)); a step that
    lowers the cost is kept and doubled, and after a sweep without gain every step halves. Stops after `evals` cost
    evaluations, or when the time left falls below `reserve` (stats time_capped)."""
    p = np.array(p0, dtype=float)
    t = time.monotonic()
    best = cost(priority_fn, p, sets)
    first_s = time.monotonic() - t
    used, gains, capped = 1, 0, False
    steps = np.maximum(np.abs(p), 1.0)
    reserve = reserve(first_s)
    while used < evals and p.size:
        improved = False
        for i in range(p.size):
            for sign in (1.0, -1.0):
                if used >= evals or time.monotonic() > deadline - reserve:
                    capped = used < evals
                    break
                q = p.copy()
                q[i] += sign * steps[i]
                try:
                    c = cost(priority_fn, q, sets)
                except Exception:
                    c = (math.inf, 0)
                used += 1
                if c < best:
                    best, p, improved = c, q, True
                    steps[i] *= 2.0
                    gains += 1
                    break
            if capped or used >= evals:
                break
        if capped or used >= evals:
            break
        if not improved:
            steps *= 0.5
    return p, {"evals": used, "eval_budget": evals, "gains": gains, "train_bins": best[0], "time_capped": capped,
               "first_eval_s": round(first_s, 4)}


def search(best, budget_s, seed):
    t0 = time.monotonic()
    opts = best if isinstance(best, dict) else {}
    s = int(opts.get("set", 0))
    base = int(opts.get("eval_base", SEED_EVAL))
    evals = int(opts.get("evals", EVALS_DEFAULT))
    p0 = np.asarray(init_params(np.random.default_rng(seed)), dtype=float).ravel()
    if p0.size > MAX_PARAMS or not np.all(np.isfinite(p0)):
        raise ValueError(f"init_params must return at most {MAX_PARAMS} finite numbers, got {p0.size}")
    if budget_s <= SMOKE_S:          # the smoke check: no fit; the problem checks this packing but never scores it
        out = [pack(items, priority, p0)[0] for items in instance_set(base, s, *EVAL_SHAPE)]
        return {"set": s, "eval_base": base, "assignments": out, "params": [float(v) for v in p0], "smoke": True,
                "stats": {"evals": 0, "eval_budget": evals, "n_params": int(p0.size)}}
    train = instance_set(SEED_TRAIN, s, *TRAIN_SHAPE)
    ratio = EVAL_SHAPE[0] * EVAL_SHAPE[1] / (TRAIN_SHAPE[0] * TRAIN_SHAPE[1])
    params, stats = fit(priority, p0, train, evals, t0 + budget_s, lambda first_s: 1.5 * ratio * first_s + 0.3)
    out = [pack(items, priority, params)[0] for items in instance_set(base, s, *EVAL_SHAPE)]
    stats.update(n_params=int(p0.size), seconds=round(time.monotonic() - t0, 3))
    return {"set": s, "eval_base": base, "assignments": out, "params": [float(v) for v in params], "stats": stats}
