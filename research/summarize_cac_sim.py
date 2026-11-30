"""Summarise research/cac_scale_sim.py results: per world x arm, compounding endpoints and compute.

    python3 -I research/summarize_cac_sim.py results/cac_scale_sim

Columns:
    solve_g0..g3  sealed solve rate, mean over the cycles of each generation (and over seeds)
    cost_last     mean sealed cost (units, unsolved = budget) in the last generation
    beta_last     within-generation slope of log cost vs log k over the last generation's sealed stream
    gamma         slope of log(mean sealed cost per generation) over generations (< 0 = compounding)
    overhead      non-sealed compute (wake + admission + compile gate + discovery), in budget-units of tasks
"""

from __future__ import annotations

import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path


def ols(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0


def main(d: str) -> None:
    runs = defaultdict(list)
    sweeps = defaultdict(list)
    for f in sorted(Path(d).glob("*.json")):
        r = json.loads(f.read_text())
        if "solve_by_budget_mult" in r:
            sweeps[r["world"]].append(r["solve_by_budget_mult"])
        else:
            runs[(r["world"], r["arm"])].append(r)
    order = ["base", "exit", "lib", "cacg-nogrow", "cacg", "disc", "full", "oracle",
             "disc-gated", "cacg+", "full-gated", "orclib", "orclib-lag1", "orclib-rec", "orclib-amp4", "orclib-amp4-rec",
             "cacg+rec", "amp4", "amp4-rec", "noisy", "noisy-agree"]
    order += sorted({a for (_, a) in runs} - set(order))
    for world in ("iid", "grammar"):
        print(f"\n## world = {world}\n")
        some = next((v for (w, _), v in runs.items() if w == world), None)
        if not some:
            continue
        G = max(c["generation"] for c in some[0]["cycles"]) + 1
        print("| arm | seeds | " + " | ".join(f"solve g{g}" for g in range(G)) +
              " | last gen vs base (95% CI) | cost last gen | beta last gen | gamma | overhead (task-budgets) | library | rules | false-rule rate |")
        print("|---|---|" + "---|" * G + "---|---|---|---|---|---|---|---|")
        base_last = {r["seed"]: [x for c in r["cycles"] if c["generation"] == G - 1 for x in c["sealed_solved"]]
                     for r in runs.get((world, "base"), [])}
        for arm in order:
            rs = runs.get((world, arm))
            if not rs:
                continue
            G = max(c["generation"] for c in rs[0]["cycles"]) + 1
            budget = rs[0]["cfg"]["budget"]
            solve = [[] for _ in range(G)]
            cost = [[] for _ in range(G)]
            betas, gammas, overheads, libs, rules, frr = [], [], [], [], [], []
            for r in rs:
                per_gen_cost = []
                for g in range(G):
                    cs = [c for c in r["cycles"] if c["generation"] == g]
                    solve[g].append(sum(c["sealed_solve"] for c in cs) / len(cs))
                    costs = [x for c in cs for x in c["sealed_costs"]]
                    per_gen_cost.append(sum(costs) / len(costs))
                    cost[g].append(per_gen_cost[-1])
                    if g == G - 1:
                        betas.append(ols([math.log(k + 1) for k in range(len(costs))], [math.log(x) for x in costs]))
                gammas.append(ols(list(range(G)), [math.log(x) for x in per_gen_cost]))
                led = r["ledger"]
                overheads.append(sum(v for k, v in led.items() if k != "sealed") / budget)
                libs.append(r["cycles"][-1]["library"])
                rules.append(r["cycles"][-1]["forbidden"])
                frr.append(r.get("discovery", {}).get("false_rule_rate", 0.0))
            m = lambda xs: sum(xs) / len(xs)  # noqa: E731
            diffs = []
            for r in rs:
                mine = [x for c in r["cycles"] if c["generation"] == G - 1 for x in c["sealed_solved"]]
                other = base_last.get(r["seed"])
                if other and len(other) == len(mine):
                    diffs += [int(a) - int(b) for a, b in zip(mine, other)]
            ci = "–"
            if diffs and arm != "base":
                rng = random.Random(0)
                boots = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(2000))
                ci = f"{m(diffs):+.3f} [{boots[50]:+.3f}, {boots[1949]:+.3f}]"
            print(f"| {arm} | {len(rs)} | " + " | ".join(f"{m(solve[g]):.3f}" for g in range(G)) +
                  f" | {ci} | {m(cost[G - 1]):.0f} | {m(betas):+.3f} | {m(gammas):+.3f} | {m(overheads):.0f} | "
                  f"{m(libs):.1f} | {m(rules):.0f} | {m(frr):.4f} |")
        if sweeps.get(world):
            ks = sorted(sweeps[world][0], key=lambda k: int(k))
            print("\nRaw compute (base solver, last sealed stream): solve rate at budget x " +
                  ", ".join(f"{k}: {sum(s[k] for s in sweeps[world]) / len(sweeps[world]):.3f}" for k in ks))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/cac_scale_sim")
