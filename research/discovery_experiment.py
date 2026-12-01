"""Pre-registered test of Sweep-4 Lead 2: does knowledge compound ACROSS problems in discovery mode?

Portfolio: 30 superoptimisation problems per seed (random 10-symbol programs over 8 list primitives; the
evaluator is exact equivalence on 40 sealed inputs). Every arm gets the same number of evaluator calls per
problem per round (rule verification is charged as an evaluation too). Arms:
  independent    random shorter-window proposals only
  local          + rewrite rules learned on THIS problem only (reuse within a problem)
  shared         + rules learned on ANY problem, tried first everywhere (cross-problem compounding)
  shared-random  + a list of random (W -> R) pairs of the same size as shared's, never verified
                 (controls for "having a list to try"; non-holding pairs are dropped on first failure)
Metric: total records-length reduction across the portfolio vs cumulative evaluations; primary endpoint =
total length reduction at equal evaluations after 20 rounds.
Prediction: shared > local > independent; shared > shared-random.
Falsified if shared - local has a 95% CI including 0 or below (no cross-problem compounding).

    python research/discovery_experiment.py --seeds 0 1 2 3 4 5 6 7 8 9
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
from absorption_experiment import BASE  # noqa: E402

from medha.compounding.discovery_portfolio import Problem, Superoptimiser  # noqa: E402

SYMS = {s.name: s.fn for s in BASE}


def run(arm: str, seed: int, n_problems=30, length=10, rounds=20, per_round=10) -> dict:
    rng = random.Random(seed)
    tests = [[rng.randint(-5, 9) for _ in range(rng.randint(0, 8))] for _ in range(40)]
    fresh = [[rng.randint(-9, 12) for _ in range(rng.randint(0, 9))] for _ in range(40)]
    opt = Superoptimiser(SYMS, tests, fresh, seed=seed)
    names = list(SYMS)
    probs = []
    for k in range(n_problems):
        prog = tuple(rng.choice(names) for _ in range(length))
        probs.append(Problem(f"p{k}", prog, len(prog)))
    shared: list = []
    local = {p.name: [] for p in probs}
    curve = []
    for _ in range(rounds):
        if arm == "shared-random":   # size-matched to what `shared` would know: refilled with random pairs
            while len(shared) < len(curve):
                w = rng.randint(2, 3)
                shared.append((tuple(rng.choice(names) for _ in range(w)),
                               tuple(rng.choice(names) for _ in range(rng.randint(0, w - 1)))))
        for p in probs:
            for _ in range(per_round):
                if arm == "independent":
                    opt.step(p, [], None)
                elif arm == "local":
                    opt.step(p, local[p.name], local[p.name])
                elif arm == "shared":
                    opt.step(p, shared, shared)
                else:
                    opt.step(p, shared, None)
        curve.append({"evals": opt.evals, "reduction": sum(p.initial_len - len(p.program) for p in probs)})
    return {"curve": curve, "final": curve[-1], "rules": len(shared) if arm == "shared" else
            (sum(len(v) for v in local.values()) if arm == "local" else 0)}


def run_stream(arm: str, seed: int, arrivals=5, rounds=20, per_problem=20, length=10) -> dict:
    """PRE-REGISTERED FOLLOW-UP (written before running): new problems ARRIVE every round (C1: the evaluator
    keeps supplying new targets). Each new problem gets the same evaluation budget. Primary endpoint:
    length reduction per 1,000 evaluations on problems arriving in rounds 11-20 (late arrivals, which can
    only benefit from what earlier problems taught). Falsified if shared - local has a CI including 0."""
    rng = random.Random(seed)
    tests = [[rng.randint(-5, 9) for _ in range(rng.randint(0, 8))] for _ in range(40)]
    fresh = [[rng.randint(-9, 12) for _ in range(rng.randint(0, 9))] for _ in range(40)]
    opt = Superoptimiser(SYMS, tests, fresh, seed=seed)
    names, shared, late_red, late_evals = list(SYMS), [], 0, 0
    for rnd in range(rounds):
        if arm == "shared-random":
            while len(shared) < rnd * 2:
                w = rng.randint(2, 3)
                shared.append((tuple(rng.choice(names) for _ in range(w)),
                               tuple(rng.choice(names) for _ in range(rng.randint(0, w - 1)))))
        for k in range(arrivals):
            p = Problem(f"r{rnd}p{k}", tuple(rng.choice(names) for _ in range(length)), length)
            local: list = []
            e0 = opt.evals
            for _ in range(per_problem):
                if arm == "independent":
                    opt.step(p, [], None)
                elif arm == "local":
                    opt.step(p, local, local)
                elif arm == "shared":
                    opt.step(p, shared, shared)
                else:
                    opt.step(p, shared, None)
            if rnd >= 10:
                late_red += p.initial_len - len(p.program)
                late_evals += opt.evals - e0
    return {"late_per_1k": 1000 * late_red / max(1, late_evals), "rules": len(shared)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--out", default="results/discovery")
    ap.add_argument("--stream", action="store_true", help="pre-registered follow-up: problems arrive each round")
    args = ap.parse_args()
    if args.stream:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        arms = ("independent", "local", "shared", "shared-random")
        res = {a: [run_stream(a, s) for s in args.seeds] for a in arms}
        rng = random.Random(0)

        def ci(d):
            b = sorted(statistics.mean(rng.choice(d) for _ in d) for _ in range(4000))
            return [round(statistics.mean(d), 2), round(b[100], 2), round(b[3899], 2)]
        summary = {a: round(statistics.mean(r["late_per_1k"] for r in rs), 2) for a, rs in res.items()}
        summary["shared_rules"] = round(statistics.mean(r["rules"] for r in res["shared"]), 1)
        for x, y in (("shared", "local"), ("shared", "independent"), ("shared", "shared-random")):
            summary[f"{x}_minus_{y}"] = ci([a["late_per_1k"] - b["late_per_1k"] for a, b in zip(res[x], res[y])])
        (out / "stream_summary.json").write_text(json.dumps(summary, indent=1))
        print(json.dumps(summary, indent=1))
        return
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    arms = ("independent", "local", "shared", "shared-random")
    res = {a: [run(a, s) for s in args.seeds] for a in arms}
    rng = random.Random(0)

    def ci(d):
        b = sorted(statistics.mean(rng.choice(d) for _ in d) for _ in range(4000))
        return [round(statistics.mean(d), 2), round(b[100], 2), round(b[3899], 2)]
    # compare at EQUAL evaluations: reduction per 1,000 evaluations (arms spend slightly different amounts)
    eff = {a: [r["final"]["reduction"] / r["final"]["evals"] * 1000 for r in rs] for a, rs in res.items()}
    summary = {a: {"reduction": round(statistics.mean(r["final"]["reduction"] for r in rs), 1),
                   "evals": round(statistics.mean(r["final"]["evals"] for r in rs)),
                   "per_1k_evals": round(statistics.mean(eff[a]), 2),
                   "rules": round(statistics.mean(r["rules"] for r in rs), 1)} for a, rs in res.items()}
    for x, y in (("shared", "local"), ("shared", "independent"), ("local", "independent"), ("shared", "shared-random")):
        summary[f"{x}_minus_{y}_per_1k"] = ci([a - b for a, b in zip(eff[x], eff[y])])
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "runs.json").write_text(json.dumps(res))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
