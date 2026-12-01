"""Measure Medha's best configuration against the four conditions for an ever-growing horizon.

Growing hierarchical world, 30 generations, the surviving configuration (amplification margin + self-
distilled search policy + verified mined library). Each generation the UnboundednessMeter
(medha/autonomy/meter.py) records, from governance-owned quantities only:
  verified bits V_t   description bits saved on this generation's CERTIFIED programs by the macros admitted
                      this generation (sum over uses of (len(body) - 1) * log2 |vocabulary|): new verified
                      structure, not re-counting what the library already compressed
  compute             symbol evaluations
  sealed score        share of the oracle on fresh world tasks (deployed depth 2)
  depth-cost slope    log(evals to solve) vs program length, this generation
and reports C1 (V_t not summable), C2 (slope improving), C3 (frontier monotone), C4 (returns r with CI).

    python research/unboundedness_run.py --seeds 0 1 2 3 4 5 6 7 8 9 --generations 30
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from absorption_experiment import BASE, World, mine  # noqa: E402

from medha.autonomy import UnboundednessMeter  # noqa: E402
from medha.compounding.abduction import BoundedSearch  # noqa: E402
from medha.compounding.policy_search import BigramPolicy, GuidedSearch  # noqa: E402


def slope(cost_by_len):
    pts = [(L, math.log(max(1.0, statistics.mean(v)))) for L, v in cost_by_len.items() if v and L > 0]
    if len(pts) < 2:
        return None
    mx, my = statistics.mean(x for x, _ in pts), statistics.mean(y for _, y in pts)
    den = sum((x - mx) ** 2 for x, _ in pts)
    return sum((x - mx) * (y - my) for x, y in pts) / den if den else None


def topk_symbols(symbols, certified, k: int, recent: int = 300):
    """DeepCoder-style vocabulary narrowing: the k most-used library symbols in recent certified programs,
    plus every base primitive (never removed)."""
    from collections import Counter
    use = Counter(n for p in certified[-recent:] for n in p)
    lib = [s for s in symbols if s.name not in {b.name for b in BASE}]
    keep = {s.name for s in sorted(lib, key=lambda s: -use[s.name])[:k]}
    return BASE + [s for s in lib if s.name in keep]


def run(seed: int, generations: int, tasks: int = 30, mine_k: int = 2, prune: int = 0, budget: int = 600,
        growth: float = 1.0, topk: int = 0, recent: int = 600, adaptive: bool = False, decay: float | None = None,
        mine_window: int = 1) -> dict:
    """topk: narrow the vocabulary per search (0 = off); recent: policy fitted on the last N certified
    programs; adaptive: one shared pool per generation (tasks x budget): pass 1 at budget/3 on every task,
    then the remaining pool is spread over the unsolved tasks."""
    """mine_k: absorption capacity; prune: retire macros unused for `prune` generations (CAC-G turnover;
    0 = never); budget: wake search budget (reach)."""
    world, lib, certified, meter = World(seed), [], [], UnboundednessMeter()
    last_used: dict = {}
    recent_solved: list = []
    for g in range(generations):
        world.grow(g)
        symbols = BASE + lib
        search_syms = topk_symbols(symbols, certified, topk) if topk else symbols
        pol = BigramPolicy().fit(certified[-recent:], decay=decay)
        solved, evals, cost_by_len = [], 0, {}
        b = int(budget * growth ** g)                       # growth > 1: reach compute grows per generation
        batch = [world.task() for _ in range(tasks)]
        first = b // 3 if adaptive else b
        unsolved = []
        for ex in batch:
            s = GuidedSearch(4, first, pol)
            p = s.solve(ex, search_syms)
            if p is None and topk:                      # narrowed search failed: fall back to the full vocabulary
                s2 = GuidedSearch(4, max(0, first - s.evals), pol)
                p = s2.solve(ex, symbols)
                s.evals += s2.evals
            evals += s.evals
            if p is not None:
                solved.append(p)
                cost_by_len.setdefault(len(p), []).append(s.evals)
            else:
                unsolved.append(ex)
        if adaptive and unsolved:
            pool = tasks * b - evals
            for ex in unsolved:
                share = max(0, pool // max(1, len(unsolved)))
                s = GuidedSearch(4, share, pol)
                p = s.solve(ex, search_syms)
                evals += s.evals
                pool -= s.evals
                if p is not None:
                    solved.append(p)
                    cost_by_len.setdefault(len(p), []).append(s.evals)
        certified += solved
        for p in solved:
            for n in p:
                last_used[n] = g
        recent_solved.append(solved)
        pool = [p for gen in recent_solved[-mine_window:] for p in gen if all(n in {x.name for x in symbols} for n in p)]
        new = mine(pool, symbols, mine_k, prefix=f"m{g}_")
        lib += new
        for m in new:
            last_used[m.name] = g
        if prune:
            lib = [m for m in lib if g - last_used.get(m.name, g) < prune]
        vocab = len(BASE) + len(lib)
        bits = 0.0
        for m in new:   # bits saved by this generation's new macros on this generation's certified programs
            parts = m.body
            uses = sum(1 for p in solved for i in range(len(p) - 1)
                       if tuple(b for n in p[i:i + 2] for b in next(x for x in symbols if x.name == n).body) == parts)
            bits += uses * (len(parts) - 1) * math.log2(vocab)
        sealed = [world.task() for _ in range(30)]
        o = sum(BoundedSearch(2).solve(ex, BASE + world.concepts) is not None for ex in sealed)
        sc = sum(BoundedSearch(2).solve(ex, BASE + lib) is not None for ex in sealed) / max(1, o)
        meter.record(bits, evals, sc, slope(cost_by_len))
    rep = meter.report(tolerance=0.05, window=3)   # 30 sealed tasks: SE of a share ~0.07
    rep["scores"] = [round(c["score"], 3) for c in meter.cycles]
    rep["bits"] = [round(c["bits"], 1) for c in meter.cycles]
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--generations", type=int, default=30)
    ap.add_argument("--out", default="results/unboundedness")
    ap.add_argument("--mine-k", type=int, default=2)
    ap.add_argument("--prune", type=int, default=0)
    ap.add_argument("--budget", type=int, default=600)
    ap.add_argument("--growth", type=float, default=1.0, help="search budget multiplier per generation")
    ap.add_argument("--topk", type=int, default=0)
    ap.add_argument("--recent", type=int, default=600)
    ap.add_argument("--adaptive", action="store_true")
    ap.add_argument("--decay", type=float, default=None, help="smooth recency weight per program")
    ap.add_argument("--mine-window", type=int, default=1, help="mine over the last N generations' solutions")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    reps = [run(s, args.generations, mine_k=args.mine_k, prune=args.prune, budget=args.budget, growth=args.growth,
                topk=args.topk, recent=args.recent, adaptive=args.adaptive, decay=args.decay,
                mine_window=args.mine_window) for s in args.seeds]

    def frac(key, field):
        vals = [r[key][field] for r in reps if r[key] is not None]
        return round(sum(bool(v) for v in vals) / max(1, len(vals)), 2)

    def mean(key, field):
        vals = [r[key][field] for r in reps if r[key] is not None]
        return round(statistics.mean(vals), 3) if vals else None
    summary = {"seeds": len(reps), "generations": args.generations,
               "C1_info_exponent_mean": mean("C1_information", "exponent"),
               "C1_not_summable_share": frac("C1_information", "not_summable"),
               "C2_slope_trend_mean": mean("C2_reach", "trend"), "C2_improving_share": frac("C2_reach", "improving"),
               "C3_frontier_drops_mean": round(statistics.mean(r["C3_capacity"]["drops"] for r in reps), 2),
               "C3_monotone_share": frac("C3_capacity", "monotone"),
               "C4_r_mean": mean("C4_returns", "r"), "C4_positive_share": frac("C4_returns", "positive"),
               "C4_compounding_share": frac("C4_returns", "compounding"),
               "unbounded_so_far_share": round(sum(r["unbounded_so_far"] for r in reps) / len(reps), 2),
               "score_by_generation": [round(statistics.mean(r["scores"][g] for r in reps), 3)
                                       for g in range(args.generations)],
               "bits_by_generation": [round(statistics.mean(r["bits"][g] for r in reps), 1)
                                      for g in range(args.generations)]}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "runs.json").write_text(json.dumps(reps, default=str))
    print(json.dumps({k: v for k, v in summary.items() if not k.endswith("generation")}, indent=1))
    print("score:", summary["score_by_generation"])
    print("bits: ", summary["bits_by_generation"])


if __name__ == "__main__":
    main()
