"""Pre-registered test of Sweep-4 Lead 1: Target-Anchored Variants (TAV) vs replaying unsolved targets.

Self-proposal, re-tethered to a fixed external target (AlphaProof's test-time variants; PowerPlay's
"simplest still-unsolved"). Train 12 generations in the growing world with the surviving search channel
(bigram policy, depth 4, budget 600). Targets = world tasks from generations 8-11 that the wake search did
NOT solve (up to 50 per seed). Then 3 rounds; every arm spends the same budget per target per round, and
the policy is refit on everything certified between rounds:
  replay     re-attempt the full target (the control that beat the challenger by 0.206)
  random     3 variants, each one random example of the target (budget/3 each)
  tav        a ladder of simplified specifications: the shortest-input example, then the two shortest,
             then the full spec (budget/3 each); every program found on a variant is tried on the full spec
A target counts as solved only when a program passes ALL its examples. Metric: share of targets solved.
Falsified if tav - replay has a 95% CI including 0 or below, or tav <= random.

    python research/target_variant_experiment.py --seeds 0 1 2 3 4 5 6 7 8 9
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

from medha.compounding.abduction import _key  # noqa: E402
from medha.compounding.policy_search import BigramPolicy, GuidedSearch  # noqa: E402


def fits(prog, examples, symbols) -> bool:
    by = {s.name: s for s in symbols}
    try:
        for x, y in examples:
            v = list(x)
            for n in prog:
                v = by[n].fn(v)
            if _key([v]) != _key([y]):
                return False
        return True
    except Exception:  # noqa: BLE001
        return False


def train(seed, generations=12, tasks=30):
    world, lib, certified, targets = World(seed), [], [], []
    for g in range(generations):
        world.grow(g)
        symbols = BASE + lib
        pol = BigramPolicy().fit(certified)
        solved = []
        for _ in range(tasks):
            ex = world.task()
            p = GuidedSearch(4, 600, pol).solve(ex, symbols)
            if p is not None:
                solved.append(p)
            elif g >= 8:
                targets.append(ex)
        certified += solved
        lib += mine(solved, symbols, 2, prefix=f"m{g}_")
    return BASE + lib, certified, targets[:50]


def attempt(arm, ex, symbols, pol, budget, rng):
    if arm == "replay":
        p = GuidedSearch(4, budget, pol).solve(ex, symbols)
        return p, [] if p is None else [p]
    if arm == "random":
        specs = [[rng.choice(ex)] for _ in range(3)]
    else:
        order = sorted(ex, key=lambda xy: len(xy[0]))
        specs = [order[:1], order[:2], ex]
    found = []
    for spec in specs:
        p = GuidedSearch(4, budget // 3, pol).solve(spec, symbols)
        if p is not None:
            found.append(p)
            if fits(p, ex, symbols):
                return p, found
    return None, found


def run(arm, seed, rounds=3, budget=600):
    rng = random.Random(seed)
    symbols, certified, targets = train(seed)
    open_t, done = list(targets), 0
    for _ in range(rounds):
        pol = BigramPolicy().fit(certified)
        still = []
        for ex in open_t:
            p, found = attempt(arm, ex, symbols, pol, budget, rng)
            certified += found           # variant solutions are certified for their variant (exact)
            if p is not None:
                done += 1
            else:
                still.append(ex)
        open_t = still
    return {"targets": len(targets), "solved": done, "share": done / max(1, len(targets))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--out", default="results/target_variants")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {a: [run(a, s) for s in args.seeds] for a in ("replay", "random", "tav")}
    rng = random.Random(0)

    def ci(d):
        b = sorted(statistics.mean(rng.choice(d) for _ in d) for _ in range(4000))
        return [round(statistics.mean(d), 3), round(b[100], 3), round(b[3899], 3)]
    summary = {a: {"share": round(statistics.mean(r["share"] for r in rs), 3),
                   "targets": round(statistics.mean(r["targets"] for r in rs), 1)} for a, rs in res.items()}
    summary["tav_minus_replay"] = ci([t["share"] - r["share"] for t, r in zip(res["tav"], res["replay"])])
    summary["tav_minus_random"] = ci([t["share"] - r["share"] for t, r in zip(res["tav"], res["random"])])
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "runs.json").write_text(json.dumps(res))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
