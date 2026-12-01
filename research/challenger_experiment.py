"""Pre-registered test: does a regret-curated challenger (Medha proposing its own tasks) improve learning
of the WORLD's growing structure, at the same number of tasks and the same search budget?

Growing hierarchical world (research/absorption_experiment.py). Every arm: wake search = the surviving
self-distilled policy at depth 4, budget 600 (the integrated search channel); mining as before; sealed
evaluation = deployed depth-2 search on fresh WORLD tasks, as a share of the oracle. Per generation:
  world      30 world tasks
  challenger 20 world tasks + 10 self-proposed: regret-curated edits over the CURRENT vocabulary
  random     20 world tasks + 10 self-proposed by random edits of seeds (same novelty filter)
  frozen     as challenger, but edits may only use base primitives (encoding frozen at generation 0)
Prediction: challenger > world and > random on late share (last 4 generations), and frozen's ANNECS
grows slower than challenger's. Falsified if challenger <= world or challenger <= random (paired, 95% CI).
Exploratory --scarce: the world supplies 10 tasks; the other 20 slots are past unsolved world tasks
(replay, reported as "world") vs self-proposed tasks.

    python research/challenger_experiment.py --seeds 0 1 2 3 4 5 6 7 8 9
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

from medha.compounding.abduction import BoundedSearch  # noqa: E402
from medha.compounding.policy_search import BigramPolicy, GuidedSearch  # noqa: E402
from medha.curriculum import Challenger  # noqa: E402


def runner(symbols):
    by = {s.name: s for s in symbols}

    def run(p, x):
        for n in p:
            x = by[n].fn(x)
        return x
    return run


def task_from(program, run, rng):
    ex = []
    for _ in range(4):
        xs = [rng.randint(-5, 9) for _ in range(rng.randint(3, 7))]
        ex.append((xs, run(program, list(xs))))
    return ex


def experiment(arm: str, seed: int, generations: int, n_world: int, n_self: int, scarce: bool = False) -> dict:
    rng = random.Random(seed)
    unsolved: list = []
    world, lib, certified = World(seed), [], []
    probes = [[rng.randint(-5, 9) for _ in range(rng.randint(3, 7))] for _ in range(8)]
    ch = None
    shares, annecs = [], []
    for g in range(generations):
        world.grow(g)
        symbols = BASE + lib
        run = runner(symbols)
        if ch is None:
            ch = Challenger(run, probes, seed=seed)
        ch.run = run
        pol = BigramPolicy().fit(certified)
        k_world = n_world if arm == "world" else n_world - n_self
        tasks = [(None, world.task()) for _ in range(k_world)]
        if arm == "replay":   # scarce regime control: re-attempt past unsolved WORLD tasks (equal compute)
            tasks += [(None, ex) for ex in rng.sample(unsolved, min(n_self, len(unsolved)))] if unsolved else []
            tasks += [(None, world.task()) for _ in range(n_self - (min(n_self, len(unsolved)) if unsolved else 0))] \
                if not scarce else []
        if arm not in ("world", "replay"):
            vocab = [s.name for s in (BASE if arm == "frozen" else symbols)]
            seeds = certified[-50:] or [(b.name,) for b in BASE]
            progs = ch.propose(n_self, vocab, seeds=seeds, random_edits=(arm == "random"))
            tasks += [(p, task_from(p, run, rng)) for p in progs]
        solved = []
        for prog, ex in tasks:
            p = GuidedSearch(4, 600, pol).solve(ex, symbols)
            if p is not None:
                solved.append(p)
            elif prog is None:
                unsolved.append(ex)
            if prog is not None:
                dep = BoundedSearch(2).solve(ex, symbols) is not None
                ch.record(prog, p is not None, dep)
        certified += solved
        lib += mine(solved, symbols, 2, prefix=f"m{g}_")
        sealed = [world.task() for _ in range(30)]
        o = sum(BoundedSearch(2).solve(ex, BASE + world.concepts) is not None for ex in sealed)
        s = sum(BoundedSearch(2).solve(ex, BASE + lib) is not None for ex in sealed)
        shares.append(s / max(1, o))
        annecs.append(ch.annecs if ch else 0)
    return {"share": shares, "late": statistics.mean(shares[-4:]), "annecs": annecs}


def ci(d, rng):
    boots = sorted(statistics.mean(rng.choice(d) for _ in d) for _ in range(4000))
    return [round(statistics.mean(d), 3), round(boots[100], 3), round(boots[3899], 3)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--generations", type=int, default=12)
    ap.add_argument("--out", default="results/challenger")
    ap.add_argument("--scarce", action="store_true", help="exploratory: 10 world tasks + 20 slots (replay vs self)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.scarce:  # EXPLORATORY (post hoc): the world supplies only 10 tasks; 20 more slots per generation
        res = {a: [experiment(a, s, args.generations, 30, 20, scarce=True) for s in args.seeds]
               for a in ("replay", "challenger", "random", "frozen")}
        res["world"] = res.pop("replay")
    else:
        res = {a: [experiment(a, s, args.generations, 30, 10) for s in args.seeds]
               for a in ("world", "challenger", "random", "frozen")}
    rng = random.Random(0)
    summary = {a: {"late_share": round(statistics.mean(r["late"] for r in rs), 3),
                   "annecs_final": round(statistics.mean(r["annecs"][-1] for r in rs), 1),
                   "annecs_slope_late": round(statistics.mean((r["annecs"][-1] - r["annecs"][5]) / 6 for r in rs), 2)}
               for a, rs in res.items()}
    for ref in ("world", "random", "frozen"):
        summary[f"challenger_minus_{ref}"] = ci([c["late"] - w["late"] for c, w in zip(res["challenger"], res[ref])], rng)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "runs.json").write_text(json.dumps(res))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
