"""The pre-registered 6.4bg analysis (research/PREREG_64bg.md): target-scale scores, the target noise floor, the H1 verdict
and the secondaries. Everything runs on this machine (the Mac), single-threaded BLAS.

    # 1. the target noise floor, before any LG run: the seed strategy's target score at seed bases 20000/21000/22000
    python scripts/eval/target_64bg.py floor --workers 4 --out results/search64bg/floor.json
    # 2. target scores: per arm and seed, the top 3 children by (Mac) grade within the first K, each pushed from the three
    #    n = 2400 starts with 2,000,000 units (resumable: finished pushes are kept in --out)
    python scripts/eval/target_64bg.py score --root results/search64bg --lg-root results/search64bg/LG-mac \\
        --workers 4 --out results/search64bg/target.json
    # 3. H1 and the secondaries
    python scripts/eval/target_64bg.py verdict --target results/search64bg/target.json --floor-file \\
        results/search64bg/floor.json --root results/search64bg --lg-root results/search64bg/LG-mac
    # (secondary) fresh-seed robustness of each arm-seed's top program (bases 9400/10400/11400, as 6.4bp)
    python scripts/eval/target_64bg.py fresh --root results/search64bg --lg-root results/search64bg/LG-mac --workers 4

Runs: <root>/<arm>-s<seed>/state.json for R and G (run on the Mac), <lg-root>/LG-s<seed>/state.json for LG (the Mac
re-grade of the Kaggle run: scripts/eval/regrade_64bp.py mac --arm LG --seeds 31 32 33 34 35). Children are counted as in
scripts/eval/analyze_64bp.py (not the seed, not a migrant copy, graded), in id order. K for a seed = LG's graded child
count (at most K_MAX = 100); without an LG run, --k (default K_MAX).

Target score (primary endpoint): a program's strategy block runs in this process from each start
results/push64b-32b/control/s{11,12,13}_n2400.json (k = 0, 1, 2) with 2,000,000 units and strategy-RNG seed 20000 + k, the
wall-clock cap effectively off; its target score is the mean final R_b over the three starts, and an arm-seed's score is
the best (lowest) target score among its top 3 children (by Mac grade; ties: the earliest). H1 passes if LG's arm-seed
score is below BOTH R's and G's by more than the floor in at least 4 of the 5 seeds (a comparison within the floor is a
loss for LG). Floor: the seed strategy's target score at seed bases 20000, 21000, 22000 (seed base + k), floor =
max(5 x sd, 1e-6) (sd: the sample standard deviation of the three scores). "The seed strategy" is the 6.4bg run's seed
program, i.e. the 6.4bp seed's configuration compiled from the grammar (--strategy seed-genome, the default); --strategy
kick measures 6.4bp's own SEED_KICK instead. --units reduces the budget for a quick check only (never a recorded floor).

Secondaries (reported, no claim without the primary): escape share at n = 600 (TAU = 1e-4) LG vs R and LG vs G, each a
one-sided sign test over the 5 seeds at alpha 0.05 (5 of 5 needed), per-seed Fisher and pooled CMH descriptive; the best
Mac grade within K; the share of children beating their parent (by more than the grade noise floor 2e-6; a child graded
exactly as its parent never counts), LG vs G, sign test over seeds; LG's rejected share (genome parse / bounds) and the
units per child.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"                     # single-threaded BLAS, set before numpy loads (workers inherit it)

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "eval"))

from analyze_64bp import cmh  # noqa: E402
from regrade_64bp import FRESH_BASES, grade, graded_children, grader, programs  # noqa: E402

from medha.discovery.problems.signed_search import SEED_VARIANTS, SignedSearch64b, run_inline  # noqa: E402
from medha.discovery.problems.signed_search_genome import REJECT_PREFIX, compile_genome, seed_genome  # noqa: E402

SEEDS = (31, 32, 33, 34, 35)
ARMS = ("R", "G", "LG")
K_MAX = 100
TOP = 3
STARTS = tuple(ROOT / "results" / "push64b-32b" / "control" / f"s{s}_n2400.json" for s in (11, 12, 13))
UNITS = 2_000_000
SEED_BASE = 20000
FLOOR_BASES = (20000, 21000, 22000)
MIN_FLOOR = 1e-6
TAU, GRADE_FLOOR = 1e-4, 2e-6
WALL_S = 10 * 24 * 3600.0                    # the wall-clock cap, effectively off


# ---------------------------------------------------------------------------------------------------- one push
def _push(job: tuple) -> tuple:
    """(key, result) of one target-scale run: block from start k, `units` units, strategy-RNG seed `seed`."""
    key, block, k, seed, units = job
    prob = SignedSearch64b()
    h = json.loads(STARTS[k].read_text())["heights"]
    t0 = time.time()
    res = run_inline(prob, block, {"heights": h, "units": units}, seed=seed, budget_s=WALL_S)
    st = res["stats"]
    s = prob.base.evaluate(res["construction"])
    return key, {"value": s.value if s.valid else math.inf, "start_value": st["start_value"], "units": st["units"],
                 "polishes": st["polishes"], "n_out": st["n_out"], "time_capped": st["time_capped"],
                 "error": st.get("error", ""), "seconds": round(time.time() - t0, 1), "start": k, "seed": seed}


def run_jobs(jobs: list[tuple], workers: int, done: dict, save=None) -> dict:
    """Every job not yet in `done`, `workers` at a time; `save(done)` after each finished one (resumable)."""
    todo = list({j[0]: j for j in jobs if j[0] not in done}.values())    # a block pushed twice is pushed once
    if not todo:
        return done
    print(f"{len(todo)} target runs to do, {workers} workers", flush=True)
    t0 = time.time()
    with get_context("spawn").Pool(max(1, min(workers, len(todo)))) as pool:
        for i, (key, res) in enumerate(pool.imap_unordered(_push, todo), 1):
            done[key] = res
            print(f"  [{i}/{len(todo)}, {time.time() - t0:.0f} s] {key}: {res['start_value']:.10f} -> "
                  f"{res['value']:.10f} ({res['units']:.0f} units, {res['seconds']:.0f} s)"
                  + (f"; error {res['error']}" if res["error"] else ""), flush=True)
            if save is not None:
                save(done)
    return done


def block_key(block: str) -> str:
    return hashlib.sha256(block.encode()).hexdigest()[:12]


def target_jobs(tag: str, block: str, base: int, units: int) -> list[tuple]:
    return [(f"{tag}/{block_key(block)}/start{k}/seed{base + k}/units{units}", block, k, base + k, units)
            for k in range(len(STARTS))]


def mean_value(done: dict, jobs: list[tuple]) -> float:
    return statistics.fmean(done[j[0]]["value"] for j in jobs)


# ---------------------------------------------------------------------------------------------------- floor
def seed_block(which: str) -> str:
    return SEED_VARIANTS["kick"] if which == "kick" else compile_genome(seed_genome())[0]


def cmd_floor(a):
    block = seed_block(a.strategy)
    jobs = {b: target_jobs(f"floor-{a.strategy}", block, b, a.units) for b in FLOOR_BASES}
    done = run_jobs([j for js in jobs.values() for j in js], a.workers, {})
    scores = {b: mean_value(done, js) for b, js in jobs.items()}
    sd = statistics.stdev(scores.values())
    floor = max(5 * sd, MIN_FLOOR)
    for b, v in scores.items():
        print(f"seed base {b}: target score {v:.10f}  (" + ", ".join(f"{done[j[0]]['value']:.10f}" for j in jobs[b]) + ")")
    print(f"sd {sd:.3e} -> floor = max(5 sd, {MIN_FLOOR:g}) = {floor:.3e}"
          + ("" if a.units == UNITS else f"   (CHECK ONLY: {a.units} units, not the registered {UNITS})"))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps({"strategy": a.strategy, "units": a.units, "bases": list(FLOOR_BASES),
                                           "scores": {str(b): v for b, v in scores.items()}, "sd": sd, "floor": floor,
                                           "runs": done}, indent=1))
        print(f"wrote {a.out}")


# ---------------------------------------------------------------------------------------------------- runs
def find_run(root: Path, arm: str, seed: int) -> Path | None:
    p = root / f"{arm}-s{seed}" / "state.json"
    if p.exists():
        return p
    hits = sorted(root.rglob(f"{arm}-s{seed}/state.json"))
    return hits[0] if hits else None


def load_runs(a) -> dict:
    """{seed: {arm: state}} for the runs found."""
    root = Path(a.root).expanduser()
    lg_root = Path(a.lg_root).expanduser() if a.lg_root else root
    out: dict = {}
    for s in a.seeds:
        for arm in a.arms:
            p = find_run(lg_root if arm == "LG" else root, arm, s)
            if p is not None:
                out.setdefault(s, {})[arm] = json.loads(p.read_text())
    return out


def k_for(runs: dict, a) -> int:
    if "LG" in runs:
        return min(len(graded_children(runs["LG"])), K_MAX)
    return a.k or K_MAX


def top_children(state: dict, k: int, n: int = TOP) -> list[dict]:
    kids = graded_children(state)[:k]
    return sorted(kids, key=lambda p: (grade(p), p["id"]))[:n]


def view(code: str) -> str:
    return SignedSearch64b().program_view(code)


# ---------------------------------------------------------------------------------------------------- score
def cmd_score(a):
    runs = load_runs(a)
    if not runs:
        sys.exit(f"no runs found under {a.root} / {a.lg_root}")
    out = Path(a.out)
    rec = json.loads(out.read_text()) if out.exists() else {}
    done = rec.get("runs", {})
    plan, jobs = {}, []
    for s, arms in sorted(runs.items()):
        k = k_for(arms, a)
        for arm, st in arms.items():
            tops = []
            for p in top_children(st, k):
                block = view(p["code"])
                js = target_jobs("program", block, SEED_BASE, a.units)      # keyed by the block's hash
                jobs += js
                tops.append((p, js))
            plan.setdefault(s, {})[arm] = (k, tops)

    def save(d):
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({**rec, "runs": d}, indent=1))

    done = run_jobs(jobs, a.workers, done, save)
    scores: dict = {}
    for s, arms in plan.items():
        for arm, (k, tops) in arms.items():
            progs = [{"program": p["id"], "grade": grade(p), "target": mean_value(done, js),
                      "per_start": [done[j[0]]["value"] for j in js]} for p, js in tops]
            best = min(progs, key=lambda r: (r["target"], r["program"]), default=None)
            scores.setdefault(str(s), {})[arm] = {"k": k, "top": progs, "score": best["target"] if best else math.inf,
                                                  "best_program": best["program"] if best else None}
            print(f"seed {s} {arm}: K={k}, top-3 " + ", ".join(f"p{r['program']} grade {r['grade']:.7f} -> target "
                                                               f"{r['target']:.10f}" for r in progs)
                  + (f"; arm-seed score {best['target']:.10f}" if best else ""))
    rec = {**rec, "units": a.units, "seed_base": SEED_BASE, "starts": [str(p.relative_to(ROOT)) for p in STARTS],
           "scores": scores}
    save(done)
    print(f"wrote {out}" + ("" if a.units == UNITS else f"   (CHECK ONLY: {a.units} units, not {UNITS})"))


# ---------------------------------------------------------------------------------------------------- verdict
def sign_p(wins: int, n: int) -> float:
    return sum(math.comb(n, j) for j in range(wins, n + 1)) / 2 ** n


def escapes(kids: list[dict]) -> int:
    def esc(p):
        cases = (p.get("detail") or {}).get("cases") or []
        ok = cases and all(c.get("valid") for c in cases) and math.isfinite(grade(p))
        return bool(ok) and any((c.get("detail") or {}).get("gain", 0.0) > TAU for c in cases)
    return sum(map(esc, kids))


def beat_parent_share(state: dict, kids: list[dict], seed_fitness: float | None) -> float:
    """Share of the children beating their parent by more than GRADE_FLOOR (a migrant parent: the program it copies; a
    seed parent: seed_fitness when given, the Mac grade of the seed program, else its recorded fitness); a child graded
    exactly as its parent never counts."""
    byid = {p["id"]: p for p in programs(state)}

    def parent_fitness(p):
        q = byid.get(p.get("parent"))
        while q is not None and q.get("patch") == "migrant":
            q = byid.get(q.get("parent"))
        if q is None:
            return None
        if q.get("patch") == "seed" and seed_fitness is not None:
            return seed_fitness
        f = q.get("fitness")
        return f if isinstance(f, (int, float)) and math.isfinite(f) else None

    wins = 0
    for p in kids:
        pf, f = parent_fitness(p), p.get("fitness")
        if pf is None or not isinstance(f, (int, float)) or not math.isfinite(f):
            continue
        wins += f > pf + GRADE_FLOOR
    return wins / len(kids) if kids else float("nan")


def proposals(state: dict) -> list[dict]:
    return [p for p in programs(state) if p.get("patch") not in ("seed", "migrant", "promoted")
            and p.get("parent") is not None]


def cmd_verdict(a):
    tgt = json.loads(Path(a.target).read_text())["scores"]
    floor = a.floor if a.floor is not None else json.loads(Path(a.floor_file).read_text())["floor"]
    print(f"target noise floor {floor:.3e}")
    runs = load_runs(a)
    h1, esc_rows, beat_rows = {}, {"R": [], "G": []}, []
    for s in a.seeds:
        t = tgt.get(str(s), {})
        if all(arm in t for arm in ARMS):
            lg = t["LG"]["score"]
            h1[s] = lg < t["R"]["score"] - floor and lg < t["G"]["score"] - floor
            print(f"seed {s}: target LG {lg:.10f}, R {t['R']['score']:.10f}, G {t['G']['score']:.10f} -> "
                  f"{'LG wins' if h1[s] else 'LG loses (or within the floor)'}")
        arms = runs.get(s, {})
        if not arms:
            continue
        k = k_for(arms, a)
        mac_seed = next((p["fitness"] for arm in ("R", "G") if arm in arms for p in programs(arms[arm])
                         if p.get("patch") == "seed" and isinstance(p.get("fitness"), (int, float))), None)
        row = {}
        for arm, st in arms.items():
            kids = graded_children(st)[:k]
            e = escapes(kids)
            best = min((grade(p) for p in kids), default=math.inf)
            bp = beat_parent_share(st, kids, mac_seed if arm == "LG" else None)
            units = [sum((c.get("detail") or {}).get("units", 0.0) for c in p["detail"]["cases"]) for p in kids]
            row[arm] = (e, len(kids), best, bp)
            print(f"  {arm}: K={len(kids)}, best Mac grade {best:.7f}, escapes {e}/{len(kids)}, beat-parent share "
                  f"{bp:.3f}, units per child {statistics.fmean(units) if units else float('nan'):.0f}")
            if arm == "LG":
                props = proposals(st)
                rej = [p for p in props if str(p.get("reason", "")).startswith(REJECT_PREFIX)]
                rep = [p for p in props if str(p.get("reason", "")).startswith(("repeat of", "unchanged copy"))]
                print(f"      LG proposals {len(props)}: rejected (genome parse / bounds) {len(rej)} "
                      f"({len(rej) / max(len(props), 1):.3f}); repeats or unchanged copies {len(rep)}")
        if "LG" in row:
            le, ln, lb, lbp = row["LG"]
            for c in ("R", "G"):
                if c in row:
                    ce, cn, cb, _ = row[c]
                    esc_rows[c].append((le, ln - le, ce, cn - ce))
                    print(f"    LG vs {c}: best grade {lb:.7f} vs {cb:.7f} "
                          f"({'LG below by > ' + format(GRADE_FLOOR, 'g') if lb < cb - GRADE_FLOOR else 'not below'})")
            if "G" in row:
                beat_rows.append((lbp, row["G"][3]))
    if h1:
        n = sum(h1.values())
        verdict = "PASS" if n >= 4 and len(h1) == 5 else ("FAIL" if len(h1) == 5 else "incomplete")
        print(f"H1 (LG below R and G by > {floor:.3e} in >= 4 of 5 seeds): {n} of {len(h1)} -> {verdict}")
    for c, ts in esc_rows.items():
        if ts:
            wins = sum(1 for a_, b_, c_, d_ in ts if a_ / max(a_ + b_, 1) > c_ / max(c_ + d_, 1))
            p = sign_p(wins, len(ts))
            pc, orr = cmh(ts)
            print(f"Secondary, escape share LG vs {c}: LG higher in {wins} of {len(ts)} seeds, one-sided sign test p = "
                  f"{p:.3g} -> {'PASS' if p <= 0.05 and len(ts) == 5 else ('FAIL' if len(ts) == 5 else 'incomplete')}"
                  f" (pooled CMH p = {pc:.3g}, MH odds ratio {orr:.2f}: descriptive)")
    if beat_rows:
        wins = sum(1 for lb, gb in beat_rows if lb > gb)
        print(f"Secondary, beat-parent share LG vs G: LG higher in {wins} of {len(beat_rows)} seeds, one-sided sign test "
              f"p = {sign_p(wins, len(beat_rows)):.3g}")


# ---------------------------------------------------------------------------------------------------- fresh
def cmd_fresh(a):
    runs = load_runs(a)
    graders = [grader(b) for b in FRESH_BASES]
    res = {}
    for s, arms in sorted(runs.items()):
        k = k_for(arms, a)
        for arm, st in arms.items():
            tops = top_children(st, k, 1)
            if not tops:
                continue
            p = tops[0]
            vals = [-(ev.score.value) if ev.score.valid else math.inf
                    for ev in (gr.grade_all([p["code"]], workers=a.workers)[0] for gr in graders)]
            res.setdefault(str(s), {})[arm] = {"program": p["id"], "grade": grade(p), "fresh": statistics.fmean(vals),
                                               "per_base": vals}
            print(f"seed {s} {arm}: K={k} top program {p['id']} grade {grade(p):.7f} -> fresh "
                  f"{statistics.fmean(vals):.7f} ({', '.join(f'{v:.7f}' for v in vals)})", flush=True)
    wins = {s: all(r["LG"]["fresh"] < r[c]["fresh"] - GRADE_FLOOR for c in ("R", "G") if c in r)
            for s, r in res.items() if "LG" in r}
    if wins:
        print(f"fresh-seed robustness (LG's top below R's and G's by > {GRADE_FLOOR:g}): {sum(wins.values())} of "
              f"{len(wins)} seeds")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def runs_args(p):
        p.add_argument("--root", default=str(ROOT / "results" / "search64bg"), help="R and G runs: <arm>-s<seed>/")
        p.add_argument("--lg-root", default="", help="LG runs (the Mac re-grade): LG-s<seed>/ (default: --root)")
        p.add_argument("--arms", nargs="*", default=list(ARMS))
        p.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
        p.add_argument("--k", type=int, default=0, help=f"K without an LG run (default {K_MAX})")

    f = sub.add_parser("floor", help="the target noise floor from the seed strategy")
    f.add_argument("--strategy", default="seed-genome", choices=["seed-genome", "kick"])
    f.add_argument("--units", type=int, default=UNITS, help="a reduced budget is a check only, never the floor")
    f.add_argument("--workers", type=int, default=4)
    f.add_argument("--out", default="")
    f.set_defaults(fn=cmd_floor)
    s = sub.add_parser("score", help="target scores of each arm-seed's top 3 children")
    runs_args(s)
    s.add_argument("--units", type=int, default=UNITS)
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--out", default=str(ROOT / "results" / "search64bg" / "target.json"))
    s.set_defaults(fn=cmd_score)
    v = sub.add_parser("verdict", help="H1 and the secondaries")
    runs_args(v)
    v.add_argument("--target", default=str(ROOT / "results" / "search64bg" / "target.json"))
    v.add_argument("--floor", type=float, default=None)
    v.add_argument("--floor-file", default=str(ROOT / "results" / "search64bg" / "floor.json"))
    v.set_defaults(fn=cmd_verdict)
    r = sub.add_parser("fresh", help="fresh-seed robustness of each arm-seed's top program")
    runs_args(r)
    r.add_argument("--workers", type=int, default=3)
    r.add_argument("--out", default="")
    r.set_defaults(fn=cmd_fresh)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
