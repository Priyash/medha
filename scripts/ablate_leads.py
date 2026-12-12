"""The four surviving leads, each switched off (or, for recency, on) in the real CAC loop, at scale.

    python scripts/ablate_leads.py --arm no-knowledge --seeds 0 1 2 --cycles 40 --out results/leads

The loop is the one GPU runs use (CACRun, open-ended world, honest depth, every lead) with an LLM that never
answers (NullBackend): what the symbolic system does by itself, the part these leads act on. Each arm changes one
switch from the reference; seeds pair the arms (same world, same task streams), so every comparison is within a
seed. Per seed a compact metrics file is written (<out>/<arm>/s<seed>.json); scripts/ablate_report.py turns the
arms into the pre-registered verdicts.

Arms (the four leads: verified knowledge, the self-distilled search policy, the amplification margin, recency):
  reference          every lead as run on GPUs (symbolic library, policy refit on all history, wake search 2x)
  no-knowledge       no symbolic library (mined, verified, search-admitted macros)
  no-policy          the search policy is never refit on the system's own certified programs (stays uniform)
  no-amplification   wake search at the deployed budget (1x)
  amp-2x-budget      the compute control for amplification: no wake margin, twice the search budget everywhere
  recency            the policy refit on the last 30 certified programs (off in the reference since 9 Dec)
  none               no library, no policy learning, no margin: the system without the three
"""

import argparse
import dataclasses
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from medha.compounding.backends import NullBackend
from medha.compounding.loop import CACRun
from medha.compounding.presets import configure

ARMS = {
    "reference": {},
    "no-knowledge": {"symbolic_mining": False},
    "no-policy": {"search_learn": False},
    "no-amplification": {"search_wake_mult": 1},
    "amp-2x-budget": {"search_wake_mult": 1, "search_budget": 1200},
    "recency": {"search_window": 30},
    "none": {"symbolic_mining": False, "search_learn": False, "search_wake_mult": 1},
}


def config(arm: str, cycles: int):
    base = configure("kaggle", grammar="growing", all_leads=True, open_ended=True, cycles=cycles)
    return dataclasses.replace(base, **ARMS[arm])


def metrics(record: dict, seconds: float) -> dict:
    """What the report compares, from one run's record."""
    cyc = record["cycles"]
    reach = [c["reach"] for c in cyc]
    sealed = [c["sealed_solve_rate"] for c in cyc if isinstance(c.get("sealed_solve_rate"), (int, float))]
    tail = lambda xs, n=5: sum(xs[-n:]) / len(xs[-n:]) if xs else None  # noqa: E731
    u, f = record.get("unboundedness") or {}, record.get("frontier") or {}
    return {"arm": None, "seed": record["seed"], "cycles": len(cyc), "reach": reach,
            "late_reach": tail(reach), "auc_reach": sum(reach) / len(reach), "final_reach": reach[-1],
            "max_reach": max(reach), "late_sealed": tail(sealed), "search_evals": sum(c.get("search_evals", 0) for c in cyc),
            "verified_bits": sum(c.get("verified_bits", 0.0) for c in cyc),
            "library": cyc[-1].get("library", 0), "late_slope": f.get("late_slope"), "still_rising": f.get("still_rising"),
            "unbounded_so_far": u.get("unbounded_so_far"), "seconds": round(seconds, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list(ARMS))
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--cycles", type=int, default=40)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out) / a.arm
    out.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        t = time.time()
        random.seed(seed)
        record = CACRun(config(a.arm, a.cycles), "cac", seed, out / "records", backend=NullBackend()).run(
            log=lambda *_: None)
        m = metrics(record, time.time() - t)
        m["arm"] = a.arm
        (out / f"s{seed}.json").write_text(json.dumps(m, indent=1))
        (out / "records" / f"cac__s{seed}.json").unlink(missing_ok=True)   # full records are large; metrics kept
        print(f"[{a.arm} s{seed}] late reach {m['late_reach']:.2f}, max {m['max_reach']}, sealed {m['late_sealed']}, "
              f"evals {m['search_evals']}, {m['seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
