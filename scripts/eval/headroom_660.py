"""Headroom above the 6.60p seed policy under the deterministic graded benchmark (PolicyBenchmark660).

Runs policies in-process (engine + policy composed exactly as NoFiveSpherePolicy660.compose does, scored with its own
evaluate()) on the benchmark's cases: n = 10, 11, 12 x 3 seeds (SEED_BASE + 100 k + n), MAX_STEPS policy steps, and
grades them with PolicyBenchmark660.grade. Results go to a JSONL file, one line per program as soon as it finishes.

  headroom_660.py grade OUT.jsonl POLICY.py [POLICY.py ...] [--base 6600] [--steps 800] [--workers 4]
  headroom_660.py mutate OUT.jsonl --count 300 [--sigma 1.0] [--rng 0]       # log-normal mutations of the seed
  headroom_660.py grid OUT.jsonl                                              # coarse grid over SAMPLE, STUCK, OUT_RANGE
  headroom_660.py regrade OUT.jsonl IN.jsonl --top 5 --base 11600            # re-grade the top programs on new seeds
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

SEEDS = ROOT / "medha/discovery/problems/seeds"
SIZES, REPEATS = (10, 11, 12), 3
CONSTS = {"SAMPLE": 12, "OUT_MIN": 5, "OUT_RANGE": 15, "IN_MIN": 3, "IN_RANGE": 5, "STUCK": 800, "KICK": 6,
          "KICK_EXTRA": 4, "KICK_TABU": 40}
LOWER = {"SAMPLE": 1, "OUT_MIN": 0, "OUT_RANGE": 1, "IN_MIN": 0, "IN_RANGE": 1, "STUCK": 5, "KICK": 1, "KICK_EXTRA": 0,
         "KICK_TABU": 1}

_inst, _code = {}, {}


def _problem(n):
    if n not in _inst:
        from medha.discovery.problems.no_five_sphere_policy import NoFiveSpherePolicy660
        _inst[n] = NoFiveSpherePolicy660(n)
    return _inst[n]


def run_case(job):
    """One (program, case): returns the case row in grading.case_result's shape."""
    pid, policy, n, seed, steps = job
    P = _problem(n)
    key = (pid, n)
    if key not in _code:
        if len(_code) > 64:
            _code.clear()
        _code[key] = compile(P.compose(policy), f"prog_{pid}_{n}", "exec")
    budget_s = 20.0 * steps / 800
    g = {"__name__": "prog"}
    t = time.time()
    try:
        exec(_code[key], g)
        res = g["search"]({"construction": [], "max_steps": steps}, budget_s, seed)
        s = P.evaluate(res)
        row = {"valid": bool(s.valid), "value": float(s.value) if s.valid else math.nan,
               "reason": "" if s.valid else str(s.reason)[:160],
               "detail": {k: v for k, v in (s.detail or {}).items() if isinstance(v, (int, float, str, bool))}}
    except Exception as e:                                       # a crash gets the worst result, as in grading
        row = {"valid": False, "value": math.nan, "reason": f"{type(e).__name__}: {e}"[:160], "detail": {}}
    row.update(case=f"n{n}s{seed}", n=n, seed=seed, budget_s=budget_s, seconds=round(time.time() - t, 2))
    return pid, row


def grade_rows(rows):
    from medha.discovery.grading import PolicyBenchmark660
    return PolicyBenchmark660.grade(None, rows)


def grade_programs(progs, out, base=6600, steps=800, workers=4):
    """progs: list of (pid, policy_text, meta). Appends one JSON line per program to `out` as each completes."""
    seeds = [(n, base + 100 * k + n) for n in SIZES for k in range(REPEATS)]
    jobs = [(pid, txt, n, s, steps) for (pid, txt, _) in progs for (n, s) in sorted(seeds, key=lambda t: -t[0])]
    meta = {pid: m for pid, _, m in progs}
    got = {pid: [] for pid, _, _ in progs}
    done = []
    with Pool(workers) as pool, open(out, "a") as f:
        for pid, row in pool.imap_unordered(run_case, jobs, chunksize=1):
            got[pid].append(row)
            if len(got[pid]) == len(seeds):
                rows = sorted(got[pid], key=lambda r: (r["n"], r["seed"]))
                rec = {"pid": pid, "grade": grade_rows(rows), "sizes": sum(r["value"] for r in rows if r["valid"]),
                       "invalid": sum(not r["valid"] for r in rows), "base": base, "steps": steps,
                       "time_capped": sum(int(r["detail"].get("time_capped", 0)) for r in rows),
                       "secs": round(sum(r["seconds"] for r in rows), 1), "meta": meta[pid],
                       "cases": [{k: r[k] for k in ("n", "seed", "valid", "value", "seconds")} |
                                 {"best_at": r["detail"].get("best_at_move")} for r in rows]}
                f.write(json.dumps(rec) + "\n")
                f.flush()
                done.append(rec)
                print(f"{pid:>24} {rec['grade']:9.4f}  sizes {rec['sizes']:.0f}  {rec['secs']}s", flush=True)
    return done


def seed_text():
    # the tabu seed these results were measured against (STUCK = 800); the default seed has STUCK = 120 since 19 Dec 2026
    return (SEEDS / "no_five_sphere_policy_stuck800.py").read_text()


def with_consts(c):
    txt = seed_text()
    for k, v in c.items():
        txt, k_n = re.subn(rf"^{k} = \d+", f"{k} = {int(v)}", txt, count=1, flags=re.M)
        assert k_n == 1, k
    return txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("out")
    ap.add_argument("files", nargs="*")
    ap.add_argument("--base", type=int, default=6600)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--count", type=int, default=300)
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--rng", type=int, default=0)
    ap.add_argument("--top", type=int, default=5)
    a = ap.parse_args()
    import numpy as np
    if a.cmd == "grade":
        progs = [(Path(f).stem, Path(f).read_text(), {"file": f}) for f in a.files]
    elif a.cmd == "mutate":
        r = np.random.default_rng(a.rng)
        progs = []
        for i in range(a.count):
            c = {k: max(LOWER[k], int(round(v * math.exp(a.sigma * r.standard_normal())))) for k, v in CONSTS.items()}
            if r.random() < 0.5:                               # half: STUCK log-uniform in [20, 1000] (ruin active)
                c["STUCK"] = int(round(math.exp(r.uniform(math.log(20), math.log(1000)))))
            progs.append((f"mut{a.rng}_{i:03d}", with_consts(c), c))
    elif a.cmd == "grid":
        progs = []
        for s, st, o in itertools.product((4, 12, 40), (60, 200, 800), (5, 40)):
            c = dict(CONSTS, SAMPLE=s, STUCK=st, OUT_RANGE=o)
            progs.append((f"grid_S{s}_T{st}_O{o}", with_consts(c), c))
    elif a.cmd == "regrade":
        recs = [json.loads(x) for f in a.files for x in Path(f).read_text().splitlines()]
        recs = sorted(recs, key=lambda r: -r["grade"])[:a.top]
        progs = [(r["pid"], with_consts(r["meta"]) if "file" not in r["meta"] else Path(r["meta"]["file"]).read_text(),
                  r["meta"]) for r in recs]
    else:
        raise SystemExit(f"unknown command {a.cmd}")
    t = time.time()
    grade_programs(progs, a.out, a.base, a.steps, a.workers)
    print(f"done {len(progs)} programs in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
