"""Pre-registered test: does VERIFIED, MINED knowledge beat a size-matched library of RANDOM macros?

The control every compounding claim needs (the discovery stream could not separate "verified rules" from "a
list of short rewrites"). Growing hierarchical world (research/absorption_experiment.py), a stream of world
tasks, wake search = the surviving channel (bigram policy, depth 4, budget 600 per task). Arms differ only in
what the library contains; the number and length distribution of macros are matched every generation:
  none     base primitives only (no library)
  mined    frequent pairs of certified programs (the CAC mechanism), certified on held-out programs
  random   the same number of macros, each a random composition of the current vocabulary with the same
           lengths as mined's macros (knowledge-free structure)
  oracle   the world's true concepts (upper bound)
Metric: sealed share of the oracle at deployed depth 2, last 4 of 12 generations.
Falsified if mined - random has a 95% CI including 0 or below.

    python research/knowledge_control_experiment.py --seeds 0 1 2 3 4 5 6 7 8 9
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

from medha.compounding.abduction import BoundedSearch, compose  # noqa: E402
from medha.compounding.policy_search import BigramPolicy, GuidedSearch  # noqa: E402


def run(arm: str, seed: int, generations: int = 12, tasks: int = 30, schedule=None) -> dict:
    """schedule: for arm "random", the mined arm's macro body lengths per generation (same seed)."""
    rng = random.Random(1000 + seed)
    world, lib, certified, shares, lengths = World(seed), [], [], [], []
    for g in range(generations):
        world.grow(g)
        if arm == "oracle":
            lib = list(world.concepts)
        elif arm == "random":
            want = schedule[g]
            while len(lib) < len(want):           # add macros to match the mined library's growth
                parts, n = [], 0
                while n < want[len(lib)]:
                    s = rng.choice(BASE + lib)
                    parts.append(s)
                    n += len(s.body)
                lib.append(compose(f"r{g}_{len(lib)}", tuple(parts)))
        symbols = BASE + lib
        pol = BigramPolicy().fit(certified)
        solved = []
        for _ in range(tasks):
            p = GuidedSearch(4, 600, pol).solve(world.task(), symbols)
            if p is not None:
                solved.append(p)
        certified += solved
        if arm == "mined":
            lib = lib + mine(solved, symbols, 2, prefix=f"m{g}_")
            lengths.append([len(m.body) for m in lib])
        sealed = [world.task() for _ in range(30)]
        o = sum(BoundedSearch(2).solve(ex, BASE + world.concepts) is not None for ex in sealed)
        s = sum(BoundedSearch(2).solve(ex, BASE + lib) is not None for ex in sealed)
        shares.append(s / max(1, o))
    return {"share": shares, "late": statistics.mean(shares[-4:]), "library": len(lib), "lengths": lengths}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--out", default="results/knowledge_control")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {a: [run(a, s) for s in args.seeds] for a in ("none", "mined", "oracle")}
    res["random"] = [run("random", s, schedule=m["lengths"]) for s, m in zip(args.seeds, res["mined"])]
    rng = random.Random(0)

    def ci(d):
        b = sorted(statistics.mean(rng.choice(d) for _ in d) for _ in range(4000))
        return [round(statistics.mean(d), 3), round(b[100], 3), round(b[3899], 3)]
    summary = {a: {"late_share": round(statistics.mean(r["late"] for r in rs), 3),
                   "library": round(statistics.mean(r["library"] for r in rs), 1)} for a, rs in res.items()}
    summary["mined_minus_random"] = ci([m["late"] - r["late"] for m, r in zip(res["mined"], res["random"])])
    summary["mined_minus_none"] = ci([m["late"] - r["late"] for m, r in zip(res["mined"], res["none"])])
    summary["random_minus_none"] = ci([m["late"] - r["late"] for m, r in zip(res["random"], res["none"])])
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "runs.json").write_text(json.dumps(res))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
