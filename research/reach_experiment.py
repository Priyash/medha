"""Pre-registered test of Sweep-2 Lead 1: does a self-distilled search policy make reach cheaper?

Same growing hierarchical world as research/absorption_experiment.py. Wake search may go to depth 4
(the amplification margin that worked) but under a hard per-task budget of symbol applications. Arms
share the budget, the mining rule and the sealed evaluation (deployed depth 2, uniform):
  uniform-E   best-first with a uniform policy (breadth-first order), budget E
  policy-E    best-first with a bigram policy refit each generation on the shortest certified programs
  full        uniform with no budget (the amp2 reference: what unlimited reach buys)
Prediction: at equal budget, policy reaches a higher share of the oracle over the last 4 generations than
uniform (one-sided, paired over seeds), and its evals-to-solve grows more slowly with program length.
Falsified if policy <= uniform at both budgets, or the depth-slope reduction is < 10%.

    python research/reach_experiment.py --seeds 0 1 2 3 4 5 6 7 8 9
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from absorption_experiment import BASE, World, mine  # noqa: E402

from medha.compounding.abduction import BoundedSearch  # noqa: E402
from medha.compounding.policy_search import (BigramPolicy, GuidedSearch, LevinPolicy, LevinSearch,  # noqa: E402
                                            UniformPolicy, ValueGuidedSearch, ValueHead)


def run(arm: str, budget: int | None, seed: int, generations: int, tasks: int) -> dict:
    world, lib, rows = World(seed), [], []
    value = None
    certified: list[tuple] = []
    certified_ex: list = []     # (examples, program) for the value head (expert iteration)
    policy = BigramPolicy()
    cost_by_len: dict = {}
    total = 0
    for g in range(generations):
        world.grow(g)
        symbols = BASE + lib
        if arm in ("policy", "value", "value-norefit"):
            pol = policy.fit(certified)
            if arm == "value" or (arm == "value-norefit" and g == 1):
                by = {x.name: x for x in symbols}
                value = ValueHead().fit(certified_ex[-400:], lambda name, xs: by[name].fn(list(xs)))
        elif arm in ("lts", "lts-search"):
            pol = LevinPolicy().fit(certified[-300:])
        else:
            pol = UniformPolicy()
        solved = []
        for ex in (world.task() for _ in range(tasks)):
            if arm in ("value", "value-norefit") and g >= 1:
                s = ValueGuidedSearch(4, budget or 10 ** 9, pol, value)
            else:
                make = LevinSearch if arm == "lts-search" else GuidedSearch
                s = make(4, budget or 10 ** 9, pol)
            p = s.solve(ex, symbols)
            total += s.evals
            if p is not None:
                solved.append(p)
                certified_ex.append((ex, p))
                cost_by_len.setdefault(len(p), []).append(s.evals)
        certified += solved
        lib += mine(solved, symbols, 2, prefix=f"m{g}_")
        sealed = [world.task() for _ in range(tasks)]
        o = sum(BoundedSearch(2).solve(ex, BASE + world.concepts) is not None for ex in sealed)
        sv = sum(BoundedSearch(2).solve(ex, BASE + lib) is not None for ex in sealed)
        rows.append(sv / max(1, o))
    pts = [(L, math.log(statistics.mean(v))) for L, v in cost_by_len.items() if L >= 1]
    slope = None
    if len(pts) >= 2:
        mx, my = statistics.mean(x for x, _ in pts), statistics.mean(y for _, y in pts)
        den = sum((x - mx) ** 2 for x, _ in pts)
        slope = sum((x - mx) * (y - my) for x, y in pts) / den if den else None
    return {"share": rows, "late": statistics.mean(rows[-4:]), "evals": total, "depth_slope": slope}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--generations", type=int, default=12)
    ap.add_argument("--tasks", type=int, default=30)
    ap.add_argument("--budgets", type=int, nargs="+", default=[150, 600])
    ap.add_argument("--out", default="results/reach")
    ap.add_argument("--arms", nargs="+", default=["uniform", "policy"],
                    help="uniform | policy (CE bigram) | lts (LTS-loss policy) | lts-search (+ LTS priority)")
    ap.add_argument("--no-full", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for b in args.budgets:
        for arm in args.arms:
            res[f"{arm}-{b}"] = [run(arm, b, s, args.generations, args.tasks) for s in args.seeds]
    if not args.no_full:
        res["full"] = [run("uniform", None, s, args.generations, args.tasks) for s in args.seeds[:3]]
    summary = {}
    rng = random.Random(0)
    for k, rs in res.items():
        slopes = [r["depth_slope"] for r in rs if r["depth_slope"] is not None]
        summary[k] = {"late_share": round(statistics.mean(r["late"] for r in rs), 3),
                      "evals": round(statistics.mean(r["evals"] for r in rs)),
                      "depth_slope": round(statistics.mean(slopes), 3) if slopes else None}
    for b in args.budgets:
        for a, ref in (("policy", "uniform"), ("lts", "policy"), ("lts-search", "policy"), ("value", "policy"),
                       ("value-norefit", "policy")):
            if f"{a}-{b}" not in res or f"{ref}-{b}" not in res:
                continue
            d = [p["late"] - u["late"] for p, u in zip(res[f"{a}-{b}"], res[f"{ref}-{b}"])]
            boots = sorted(statistics.mean(rng.choice(d) for _ in d) for _ in range(4000))
            summary[f"{a}_minus_{ref}_{b}"] = [round(statistics.mean(d), 3), round(boots[100], 3),
                                               round(boots[3899], 3)]
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "runs.json").write_text(json.dumps(res))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
