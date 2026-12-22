"""Replay a 6.4bp (6.4(b) search-program) result deterministically and check it bit for bit.

A graded 6.4bp case runs search(best, budget_s, seed) of the composed program (fixed engine + strategy block) with
  best   = {"heights": <the case's start>, "units": CASE_UNITS}   (data/benchmarks/6.4bp_cases.json)
  seed   = SEED_BASE + k = 6400 + k, k = the case's index in benchmark()   (NOT the run's --seed)
and stops on units (the wall-clock cap is a safety net; a case with stats time_capped = true is not replayable).
The engine has no other source of randomness, so with the right seed the result is reproduced bit for bit; this script
replays it with the wall-clock cap disabled (budget_s = 1e6 by default: the cap only matters if it fired).

    # a stored construction (its "strategy", "stats" and "note" name the strategy, the units and the graded case)
    python scripts/eval/replay_64b.py data/constructions/6.4b_medha_search_R_s21_n600.json
    python scripts/eval/replay_64b.py data/constructions/6.4b_medha_search_R_s21_n600.json --seed 21   # sensitivity
    # a run state: replays a program's graded cases from its stored code (default: the run's best program)
    python scripts/eval/replay_64b.py results/search64bp/R-s21/state.json [--program 25] [--case llm32b_s12]
    # options: --sandbox (through medha/core/runner.py, as the grader ran it), --units U, --budget-s S, --save PATH

Exit status 0 iff every replayed case matched bit for bit. Run single-threaded:
OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from medha.discovery.problem import SEARCH_ENTRY  # noqa: E402
from medha.discovery.problems.signed_search import SignedSearch64b  # noqa: E402

STAT_CHECK = ("units", "units_budget", "n_out", "start_value", "value", "polishes", "scores", "autoconvs", "evals",
              "improvements", "time_capped")


def run_code(code: str, start, seed: int, budget_s: float, sandbox: bool) -> dict:
    if sandbox:
        from medha.core.runner import SCIENTIFIC, ProgramRunner

        out = ProgramRunner(allowed=SCIENTIFIC).call(code, SEARCH_ENTRY, [start, budget_s, seed], budget_s=budget_s)
        if not out.ok:
            raise SystemExit(f"sandboxed run failed: {out.reason}")
        return out.value
    ns = {"__name__": "candidate"}
    exec(compile(code, "<strategy>", "exec"), ns)
    return ns[SEARCH_ENTRY](start, budget_s, seed)


def compare(got: dict, ref_heights, ref_stats: dict, ref_value=None) -> dict:
    x = np.asarray(got["construction"], dtype=np.float64)
    st = got["stats"]
    rep = {"value": st["value"], "seconds": st["seconds"], "time_capped": st["time_capped"]}
    if ref_heights is not None:
        r = np.asarray(ref_heights, dtype=np.float64)
        same = x.shape == r.shape and bool(np.array_equal(x.view(np.uint64), r.view(np.uint64)))
        rep["heights_bitwise_equal"] = same
        if x.shape == r.shape:
            rep["heights_differing"] = int(np.count_nonzero(x != r))
            rep["heights_max_abs_diff"] = float(np.abs(x - r).max())
            a, b = x / x.mean(), r / r.mean()
            rep["profile_corr"] = float(np.corrcoef(a, b)[0, 1])
    if ref_value is not None:
        rep["value_ref"] = ref_value
    diffs = {}
    for k in STAT_CHECK:
        if k in ref_stats and k in st:
            a, b = ref_stats[k], st[k]
            if isinstance(a, bool) or isinstance(b, bool):
                a, b = bool(a), bool(b)
            if a != b:
                diffs[k] = (a, b)
    rep["stats_diffs"] = diffs
    rep["match"] = rep.get("heights_bitwise_equal", True) and not diffs
    return rep


def case_index(pr: SignedSearch64b):
    return {c.name: c for c in pr.benchmark()}


def from_construction(path: Path, args, pr: SignedSearch64b):
    d = json.loads(path.read_text())
    if "strategy" not in d:
        raise SystemExit(f"{path} has no 'strategy' field: nothing to replay")
    cases = case_index(pr)
    name = args.case
    if name is None:
        m = re.search(r"graded case (\S+?)[,; )]", d.get("note", "") + " ")
        name = m.group(1) if m else None
    if name not in cases:
        raise SystemExit(f"cannot tell the graded case (got {name!r}); pass --case one of {sorted(cases)}")
    case = cases[name]
    stats = d.get("stats", {})
    units = args.units or stats.get("units_budget") or case.start["units"]
    seed = case.seed if args.seed is None else args.seed
    start = {"heights": case.start["heights"], "units": units}
    if stats.get("time_capped"):
        print("WARNING: the stored run hit the wall-clock cap (time_capped): it is not deterministic, no bitwise replay")
    print(f"{path.name}: case {name} (case seed {case.seed}), replay seed {seed}, {units:g} units, the current "
          "fixed engine (medha/discovery/seeds/signed_search_engine.py)")
    t0 = time.time()
    code = pr.compose(d["strategy"])
    got = run_code(code, start, seed, args.budget_s, args.sandbox)
    rep = compare(got, d.get("heights"), stats)
    rep.update(case=name, seed=seed, case_seed=case.seed, units=units, wall=round(time.time() - t0, 1))
    return [rep], got


def from_state(path: Path, args, pr: SignedSearch64b):
    s = json.loads(path.read_text())
    pid = s.get("best_program") if args.program is None else args.program
    prog = next((p for p in s["programs"] if p["id"] == pid), None)
    if prog is None:
        raise SystemExit(f"no program {pid} in {path}")
    code = prog["code"]
    engine_same = code.startswith(pr.prefix)
    print(f"{path}: program {pid} (run seed {s.get('seed')}); its fixed engine "
          f"{'equals' if engine_same else 'DIFFERS FROM'} the current one; replaying its stored code verbatim")
    cases = case_index(pr)
    recorded = {c["case"]: c for c in prog.get("detail", {}).get("cases", [])}
    names = [args.case] if args.case else [n for n in cases if n in recorded] or list(cases)
    best = s.get("best_construction") if s.get("best_program") == pid else None
    best_h = best.get("construction") if isinstance(best, dict) else best
    reps, last = [], None
    for name in names:
        case = cases[name]
        rec = recorded.get(name, {})
        st = dict(rec.get("detail", {}))
        if "time_capped" in st:
            st["time_capped"] = bool(st["time_capped"])
        units = args.units or st.get("units_budget") or case.start["units"]
        seed = case.seed if args.seed is None else args.seed
        ref_h = best_h if (best_h is not None and rec.get("value") == s.get("best_value")) else None
        if st.get("time_capped"):
            print(f"WARNING: case {name} hit the wall-clock cap in the run: not deterministic")
        t0 = time.time()
        got = run_code(code, {"heights": case.start["heights"], "units": units}, seed, args.budget_s, args.sandbox)
        val = pr.evaluate(got).value
        rep = compare(got, ref_h, st, rec.get("value"))
        rep["graded_value"] = val
        if "value" in rec and val != rec["value"]:
            rep["stats_diffs"]["graded_value"] = (rec["value"], val)
            rep["match"] = False
        rep.update(case=name, seed=seed, case_seed=case.seed, units=units, wall=round(time.time() - t0, 1))
        reps.append(rep)
        last = got
        print_rep(rep)
    return reps, last


def print_rep(r):
    h = ""
    if "heights_bitwise_equal" in r:
        h = (f"; heights bitwise equal: {r['heights_bitwise_equal']} ({r.get('heights_differing')} of 600 differ, "
             f"max |diff| {r.get('heights_max_abs_diff', 0):.3g}, corr {r.get('profile_corr', float('nan')):.4f})")
    print(f"  {r['case']} seed {r['seed']} (case seed {r['case_seed']}): R_b {r['value']:.13f}{h}; "
          f"stats diffs {r['stats_diffs'] or 'none'}; time_capped {r['time_capped']}; {r['wall']} s -> "
          f"{'MATCH' if r['match'] else 'NO MATCH'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("path", help="a data/constructions/6.4b_medha_search_*.json or a run's state.json")
    ap.add_argument("--case", help="the graded case (default: from the construction's note / all of the program's)")
    ap.add_argument("--program", type=int, help="program id in a state file (default: the run's best program)")
    ap.add_argument("--seed", type=int, help="override the case seed (default: SEED_BASE + case index)")
    ap.add_argument("--units", type=float, help="override the units budget (default: the recorded units_budget)")
    ap.add_argument("--budget-s", type=float, default=1e6, help="wall-clock budget (cap = 0.9x); large = cap off")
    ap.add_argument("--sandbox", action="store_true", help="run through medha/core/runner.py as the grader did")
    ap.add_argument("--save", help="write the summary (and the replayed heights) to this JSON file")
    args = ap.parse_args()
    pr = SignedSearch64b()
    path = Path(args.path)
    d = json.loads(path.read_text())
    if isinstance(d, dict) and "programs" in d:
        reps, got = from_state(path, args, pr)
    else:
        reps, got = from_construction(path, args, pr)
        print_rep(reps[0])
    if args.save:
        out = Path(args.save)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"source": str(path), "numpy": np.__version__, "replays": reps,
                                   "last_stats": got["stats"], "last_heights": got["construction"]}, indent=1,
                                  default=str))
        print(f"wrote {out}")
    ok = all(r["match"] for r in reps)
    print("ALL MATCH (bit for bit)" if ok else "MISMATCH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
