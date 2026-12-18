"""The no-LLM baseline for the problems added on 18 Dec 2026 (6.42, 6.60, 6.61): run a problem's own seed program, chained.

    python scripts/eval/baseline_seed.py --key 6.60 --minutes 20 --procs 2 --start baseline
    python scripts/eval/baseline_seed.py --key 6.60 --minutes 20 --procs 2 --start record
    python scripts/eval/baseline_seed.py --key 6.60p12 --minutes 20 --procs 4 --round-s 60   # engine + seed policy

Each of --procs worker processes (independent seeds) calls the seed program's search(best, round_s, seed) again and again
for --minutes, feeding each round the best construction so far, and scores every result with the problem's exact scorer
(a program never reports its own score). A round restarts the policy from the best set (its tabu memory is lost), so
rounds must be long: --round-s defaults to the problem's default_budget_s (60 s for 6.60p11/6.60p12), else 60 s, and a
6.60p round shorter than 60 s is refused. --start baseline begins from problem.baseline() (the "from scratch" signal:
how far a quick search gets towards the record); --start record begins from the published record construction in
data/constructions/ (can the seed improve the record at all, or is it a local optimum?). BLAS threads are pinned to 1, so
the run uses --procs cores. The summary (best value, gap to the record, trajectory, best construction) goes to --out
(default results/baselines/<key>_<start>.json; results/ is git-ignored).

The thin wrappers baseline_6_42.py, baseline_6_60.py and baseline_6_61.py call this with their problem's key.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from medha.discovery.problems import get  # noqa: E402

RECORD_FILES = {"6.42": "6.42_alphaevolve_published.json", "6.61": "6.61_alphaevolve_published.json",
                "6.60": "6.60_alphaevolve_n{n}.json",
                # 6.60 as a policy search (fixed engine + seed policy): the seed-policy-only arm
                "6.60p12": "6.60_alphaevolve_n{n}.json", "6.60p11": "6.60_alphaevolve_n{n}.json"}


def record_construction(key: str):
    p = get(key)
    name = RECORD_FILES[key].format(n=getattr(p, "n", ""))
    return json.loads((ROOT / "data" / "constructions" / name).read_text())["construction"]


def worker(args) -> dict:
    key, start, minutes, round_s, seed = args
    p = get(key)
    ns: dict = {"__name__": "__seed__"}
    exec(compile(p.seed_program(), f"<seed {key}>", "exec"), ns)      # our own seed program, not model output
    best = record_construction(key) if start == "record" else p.baseline()
    best_s = p.evaluate(best)
    t0, rnd, traj = time.time(), 0, [(0.0, best_s.value)]
    while time.time() - t0 < 60 * minutes:
        left = 60 * minutes - (time.time() - t0)
        out = ns["search"](best, max(1.0, min(round_s, left)), seed * 100_003 + rnd)
        rnd += 1
        s = p.evaluate(out)
        if s.valid and p.better(s.value, best_s.value):
            best, best_s = out, s
            traj.append((round(time.time() - t0, 1), s.value))
    return {"seed": seed, "rounds": rnd, "value": best_s.value, "trajectory": traj, "construction": best,
            "detail": {k: v for k, v in best_s.detail.items() if k != "argmin_z"}}


def main(default_key: str | None = None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--key", default=default_key, required=default_key is None, choices=sorted(RECORD_FILES))
    ap.add_argument("--minutes", type=float, default=20.0)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--round-s", type=float, default=None,
                    help="budget of one search() call (default: the problem's default_budget_s, else 60)")
    ap.add_argument("--start", choices=("baseline", "record"), default="baseline")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    p = get(a.key)
    if a.round_s is None:
        a.round_s = float(getattr(p, "default_budget_s", 60.0))
    if a.key.startswith("6.60p") and a.round_s < 60:
        ap.error("6.60p rounds restart the policy: use --round-s 60 or more (depth, not restarts)")
    jobs = [(a.key, a.start, a.minutes, a.round_s, a.seed + i) for i in range(a.procs)]
    with mp.get_context("spawn").Pool(a.procs) as pool:
        res = pool.map(worker, jobs)
    top = max(res, key=lambda r: p.fitness(p.evaluate(r["construction"])))
    gap = top["value"] - p.best_known if p.direction == "max" else p.best_known - top["value"]
    summary = {"key": a.key, "title": p.title, "start": a.start, "minutes": a.minutes, "procs": a.procs,
               "round_s": a.round_s, "best_known": p.best_known, "prior_best": p.prior_best, "best": top["value"],
               "gap_to_record": gap, "beats_record": p.beats(top["value"]), "workers": res}
    out = Path(a.out) if a.out else ROOT / "results" / "baselines" / f"{a.key.replace('.', '_')}_{a.start}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    saver = getattr(p, "save_if_record", None)           # 6.60p: a certified record goes to data/constructions/
    if saver is not None:
        path = saver(top["construction"], {"run": "scripts/eval/baseline_seed.py", "start": a.start,
                                           "minutes": a.minutes, "seed": top["seed"], "proposer": "seed policy"})
        summary["record_file"] = str(path) if path else None
    out.write_text(json.dumps(summary, indent=1))
    for r in res:
        print(f"seed {r['seed']}: {r['value']} after {r['rounds']} rounds")
    print(f"{a.key} from {a.start}: best {top['value']} vs record {p.best_known} (gap {gap:+.6g}); "
          f"beats record: {summary['beats_record']}; written to {out}")


if __name__ == "__main__":
    main()
