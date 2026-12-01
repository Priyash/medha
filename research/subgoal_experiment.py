"""Pre-registered test of Sweep-2 Lead 2: do library-built subgoals keep deep tasks reachable?

Train for 12 generations in the growing hierarchical world (research/absorption_experiment.py), with the
policy arm of research/reach_experiment.py (budget 600, depth 4). Then probe at equal per-task budgets on
IN-distribution tasks (1-2 concepts) and on tasks TWICE as deep (3-4 concepts), search depth up to 12:
  uniform     best-first, uniform policy
  policy      the self-distilled bigram policy (the surviving Lead 1)
  subgoal     policy + macro hops (frequent 2-3 symbol sequences of certified programs, longest first)
Prediction: at 2x depth, subgoal keeps >= 50% of its in-distribution solve rate, policy <= 30%.
Falsified if subgoal <= policy on deep tasks at equal budget (paired over seeds).

    python research/subgoal_experiment.py --seeds 0 1 2 3 4 5 6 7 8 9
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from absorption_experiment import BASE, World, mine  # noqa: E402

from medha.compounding.abduction import compose  # noqa: E402
from medha.compounding.policy_search import BigramPolicy, GuidedSearch, SubgoalSearch, UniformPolicy  # noqa: E402


def deep_task(world: World, k: int):
    parts = [world.rng.choice(world.concepts[-8:] or BASE) for _ in range(k)]
    prog = compose("t", tuple(parts))
    ex = []
    for _ in range(4):
        xs = [world.rng.randint(-5, 9) for _ in range(world.rng.randint(3, 7))]
        ex.append((xs, prog.fn(list(xs))))
    return ex


def train(seed: int, generations: int, tasks: int):
    world, lib, certified = World(seed), [], []
    for g in range(generations):
        world.grow(g)
        symbols = BASE + lib
        pol = BigramPolicy().fit(certified)
        solved = []
        for _ in range(tasks):
            p = GuidedSearch(4, 600, pol).solve(world.task(), symbols)
            if p is not None:
                solved.append(p)
        certified += solved
        lib += mine(solved, symbols, 2, prefix=f"m{g}_")
    return world, lib, certified


def probe(world, lib, certified, budget, n, depth_k):
    symbols = BASE + lib
    pol = BigramPolicy().fit(certified)
    macros = SubgoalSearch.frequent(certified)
    tasks = [world.task() if depth_k is None else deep_task(world, depth_k) for _ in range(n)]
    out = {}
    for arm, make in (("uniform", lambda: GuidedSearch(12, budget, UniformPolicy())),
                      ("policy", lambda: GuidedSearch(12, budget, pol)),
                      ("subgoal", lambda: SubgoalSearch(12, budget, pol, macros))):
        out[arm] = sum(make().solve(ex, symbols) is not None for ex in tasks) / n
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--generations", type=int, default=12)
    ap.add_argument("--tasks", type=int, default=30)
    ap.add_argument("--budgets", type=int, nargs="+", default=[600, 2400])
    ap.add_argument("--probe", type=int, default=40)
    ap.add_argument("--out", default="results/subgoal")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = []
    for s in args.seeds:
        world, lib, cert = train(s, args.generations, args.tasks)
        r = {"seed": s}
        for b in args.budgets:
            r[f"in_{b}"] = probe(world, lib, cert, b, args.probe, None)
            r[f"deep_{b}"] = probe(world, lib, cert, b, args.probe, random.Random(s).choice([3, 4]))
        runs.append(r)
        print(s, r, flush=True)
    rng = random.Random(0)
    summary = {}
    for b in args.budgets:
        for kind in ("in", "deep"):
            summary[f"{kind}_{b}"] = {a: round(statistics.mean(r[f"{kind}_{b}"][a] for r in runs), 3)
                                      for a in ("uniform", "policy", "subgoal")}
        d = [r[f"deep_{b}"]["subgoal"] - r[f"deep_{b}"]["policy"] for r in runs]
        boots = sorted(statistics.mean(rng.choice(d) for _ in d) for _ in range(4000))
        summary[f"subgoal_minus_policy_deep_{b}"] = [round(statistics.mean(d), 3), round(boots[100], 3),
                                                      round(boots[3899], 3)]
        for a in ("policy", "subgoal"):
            i, dp = summary[f"in_{b}"][a], summary[f"deep_{b}"][a]
            summary[f"retained_{a}_{b}"] = round(dp / i, 3) if i else None
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "runs.json").write_text(json.dumps(runs))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
