"""Pre-registered test (crawl lead from the 2026 RSI literature): do anytime-valid, online-FDR gates stop
false evolution and cut verification cost, compared with Medha's per-round gate?

A self-improvement loop proposes 300 updates in sequence. Each update's true effect on the solve rate is
drawn: 60% harmless-but-useless (0), 20% harmful (-0.02 to -0.06), 20% useful (+0.02 to +0.10). Testing
an update costs one sealed task per paired outcome (candidate vs incumbent, each 0/1 with the incumbent's
rate and the candidate's rate). Arms:
  greedy       adopt if the observed gain on 50 tasks is > 0 (the common practice criticised by TRUST)
  per-round    Medha's current adopt(): 200 tasks, one-sided bootstrap p < 0.05 per round
  sequential   e-process + LORD++ (alpha 0.05), up to 400 tasks, early stopping both ways
  (exploratory, added after the pre-registered arm adopted nothing: seq-fixed = e-process at alpha 0.05
   every round; seq-lord-front = LORD++ with front-loaded spending)
Outcomes after 300 proposals: true cumulative improvement, number of harmful and useless adoptions, and
verification tasks spent. Prediction: sequential >= per-round on true improvement, with fewer harmful
adoptions and >= 30% fewer verification tasks. Falsified if sequential's true improvement is lower than
per-round's (paired over seeds) or it saves < 10% of verification.

    python research/false_evolution_experiment.py --seeds 0 1 2 3 4 5 6 7 8 9
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medha.verification import SequentialGate  # noqa: E402


def draw_effect(rng):
    u = rng.random()
    if u < 0.6:
        return 0.0
    if u < 0.8:
        return -rng.uniform(0.02, 0.06)
    return rng.uniform(0.02, 0.10)


def paired(rng, base, eff):
    while True:
        a = rng.random() < base
        b = rng.random() < min(1.0, max(0.0, base + eff))
        yield float(b) - float(a)


def bootstrap_p(d, rng, n_boot=500):
    m = len(d)
    return sum(sum(rng.choice(d) for _ in range(m)) / m <= 0 for _ in range(n_boot)) / n_boot


def run(arm: str, seed: int, proposals: int) -> dict:
    rng, base = random.Random(seed), 0.5
    true_gain, harmful, useless, useful, spent = 0.0, 0, 0, 0, 0
    fdr = {"sequential": "lord", "seq-fixed": "fixed", "seq-lord-front": "lord-front"}.get(arm, "lord")
    gate = SequentialGate(alpha=0.05, max_tasks=400, fdr=fdr)
    for _ in range(proposals):
        eff = draw_effect(rng)
        stream = paired(rng, base, eff)
        if arm == "greedy":
            d = [next(stream) for _ in range(50)]
            spent += 50
            adopt = sum(d) > 0
        elif arm == "per-round":
            d = [next(stream) for _ in range(200)]
            spent += 200
            adopt = bootstrap_p(d, rng) < 0.05
        else:
            adopt, used = gate.test(stream)
            spent += used
        if adopt:
            base = min(0.95, max(0.05, base + eff))
            true_gain += eff
            harmful += eff < 0
            useless += eff == 0
            useful += eff > 0
    return {"true_gain": true_gain, "harmful": harmful, "useless": useless, "useful": useful, "spent": spent}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--proposals", type=int, default=300)
    ap.add_argument("--out", default="results/false_evolution")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    arms = ("greedy", "per-round", "sequential", "seq-fixed", "seq-lord-front")  # last two: exploratory (post hoc)
    res = {a: [run(a, s, args.proposals) for s in args.seeds] for a in arms}
    summary = {a: {k: round(statistics.mean(r[k] for r in rs), 3) for k in rs[0]} for a, rs in res.items()}
    d = [s["true_gain"] - p["true_gain"] for s, p in zip(res["sequential"], res["per-round"])]
    rng = random.Random(0)
    boots = sorted(statistics.mean(rng.choice(d) for _ in d) for _ in range(4000))
    summary["sequential_minus_per_round_gain"] = [round(statistics.mean(d), 3), round(boots[100], 3),
                                                   round(boots[3899], 3)]
    for a in ("sequential", "seq-fixed", "seq-lord-front"):
        summary[f"verification_saving_{a}"] = round(1 - summary[a]["spent"] / summary["per-round"]["spent"], 3)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "runs.json").write_text(json.dumps(res))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
