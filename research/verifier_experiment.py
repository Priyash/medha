"""Pre-registered test of Sweep-3 Lead 4: does dual-execution consensus + Learn-then-Test give certified
programs a bounded false-accept rate, beating a compute-matched Occam control?

Growing hierarchical world (research/absorption_experiment.py), but each task shows only 2 examples
(ambiguous on purpose) and keeps 8 hidden tests as external ground truth. Wake search (depth 3) collects up
to K programs that fit the visible examples. Arms, with the same search compute:
  first      certify the first program found (what Medha does with a single example check)
  occam      certify the shortest of the K (compute-matched control: same search, no agreement)
  consensus  cluster the K by behaviour on 12 probe inputs; certify the largest cluster's shortest program
             if its share >= tau, tau calibrated by Learn-then-Test (alpha 0.05, delta 0.1) on generation-0
             tasks labelled by their hidden tests; otherwise certify nothing
Metrics over 10 generations: false-accept rate among certified programs (vs hidden tests), certified
correct programs per generation, and the sealed true-solve share (deployed depth-2 search with the library,
judged by hidden tests). Prediction: consensus keeps realised false accepts <= 0.05 in >= 95% of
generation-seeds and retains >= 80% of occam's correct certifications; it beats occam on true-solve share.
Falsified if realised false accepts exceed 0.05 in > 5% of generation-seeds, or occam matches it.

    python research/verifier_experiment.py --seeds 0 1 2 3 4 5 6 7 8 9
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

from medha.compounding.abduction import BoundedSearch, _key, compose  # noqa: E402
from medha.verification import calibrate_share, consensus  # noqa: E402


def make_task(world: World, rng):
    newest = world.concepts[-6:] or BASE
    parts = [rng.choice(newest) if rng.random() < 0.7 else rng.choice(world.concepts or BASE)
             for _ in range(rng.choice([1, 2]))]
    prog = compose("t", tuple(parts))
    io = []
    for _ in range(10):
        xs = [rng.randint(-5, 9) for _ in range(rng.randint(2, 6))]
        io.append((xs, prog.fn(list(xs))))
    return io[:2], io[2:]


def all_fits(examples, symbols, depth, k, budget):
    """Up to k distinct programs (depth <= `depth`) that fit the examples; BFS, no dedup at the goal."""
    s = BoundedSearch(depth)
    start, goal = _key([x for x, _ in examples]), _key([y for _, y in examples])
    frontier, seen, found = {start: ()}, {start}, []
    for _ in range(depth):
        nxt = {}
        for state, prog in frontier.items():
            for sym in symbols:
                if s.evals >= budget or len(found) >= k:
                    return found, s.evals
                out = s._apply(sym, state)
                if out is None:
                    continue
                if out == goal:
                    found.append(prog + (sym.name,))
                    continue
                if out in seen:
                    continue
                seen.add(out)
                nxt[out] = prog + (sym.name,)
        frontier = nxt
    return found, s.evals


def runner(symbols):
    by = {s.name: s for s in symbols}

    def run(p, x):
        for n in p:
            x = by[n].fn(x)
        return x
    return run


def correct(p, hidden, run) -> bool:
    try:
        return all(run(p, list(x)) == y for x, y in hidden)
    except Exception:  # noqa: BLE001
        return False


def run_arm(arm: str, seed: int, generations: int, tasks: int, k: int = 12, budget: int = 4000, calib: int = 1):
    rng, prng = random.Random(seed), random.Random(10_000 + seed)
    world, lib = World(seed), []
    probes = [[prng.randint(-5, 9) for _ in range(prng.randint(2, 7))] for _ in range(12)]
    tau, rows = None, []
    for g in range(generations):
        world.grow(g)
        symbols = BASE + lib
        run = runner(symbols)
        batch = [make_task(world, rng) for _ in range(tasks)]
        if arm == "consensus" and tau is None:  # calibrate once on generation-0 tasks (external labels)
            scores, labels = [], []
            batch = batch + [make_task(world, rng) for _ in range(tasks * (calib - 1))]
            for ex, hidden in batch:
                fits, _ = all_fits(ex, symbols, 3, k, budget)
                c = consensus(fits, run, probes)
                if c.program is not None:
                    scores.append(c.share)
                    labels.append(correct(c.program, hidden, run))
            tau = calibrate_share(scores, labels, alpha=0.05, delta=0.1)
            tau = 1.01 if tau is None else tau
            batch = [make_task(world, rng) for _ in range(tasks)]  # fresh tasks after calibration
        certified, wrong = [], 0
        for ex, hidden in batch:
            fits, _ = all_fits(ex, symbols, 3, 1 if arm == "first" else k, budget)
            if not fits:
                continue
            if arm == "first":
                p = fits[0]
            elif arm == "occam":
                p = min(fits, key=len)
            else:
                c = consensus(fits, run, probes)
                p = c.program if c.share >= tau else None
            if p is None:
                continue
            certified.append(p)
            wrong += not correct(p, hidden, run)
        lib += mine(certified, symbols, 2, prefix=f"m{g}_")
        sealed = [make_task(world, rng) for _ in range(tasks)]
        dep = BoundedSearch(2)
        run2, run_o = runner(BASE + lib), runner(BASE + world.concepts)
        ok = sum(correct(p, h, run2) for ex, h in sealed if (p := dep.solve(ex, BASE + lib)) is not None)
        ok_o = sum(correct(p, h, run_o) for ex, h in sealed if (p := BoundedSearch(2).solve(ex, BASE + world.concepts))
                   is not None)
        rows.append({"certified": len(certified), "wrong": wrong, "fa": wrong / max(1, len(certified)),
                     "correct": len(certified) - wrong, "share": ok / max(1, ok_o)})
    return {"rows": rows, "tau": tau}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--generations", type=int, default=10)
    ap.add_argument("--tasks", type=int, default=30)
    ap.add_argument("--out", default="results/verifier")
    ap.add_argument("--calib", type=int, default=1, help="calibration batches (exploratory: 5)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {a: [run_arm(a, s, args.generations, args.tasks, calib=args.calib) for s in args.seeds]
           for a in ("first", "occam", "consensus")}
    summary = {}
    for a, rs in res.items():
        rows = [r for x in rs for r in x["rows"]]
        summary[a] = {"false_accept": round(sum(r["wrong"] for r in rows) / max(1, sum(r["certified"] for r in rows)), 3),
                      "gen_seeds_over_0.05": round(sum(r["fa"] > 0.05 for r in rows) / len(rows), 3),
                      "correct_per_gen": round(statistics.mean(r["correct"] for r in rows), 2),
                      "late_share": round(statistics.mean(statistics.mean(r["share"] for r in x["rows"][-4:]) for x in rs), 3)}
    summary["consensus_tau"] = [x["tau"] for x in res["consensus"]]
    rng = random.Random(0)
    d = [statistics.mean(r["share"] for r in c["rows"][-4:]) - statistics.mean(r["share"] for r in o["rows"][-4:])
         for c, o in zip(res["consensus"], res["occam"])]
    boots = sorted(statistics.mean(rng.choice(d) for _ in d) for _ in range(4000))
    summary["consensus_minus_occam_share"] = [round(statistics.mean(d), 3), round(boots[100], 3), round(boots[3899], 3)]
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "runs.json").write_text(json.dumps(res))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
