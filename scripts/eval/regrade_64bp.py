"""Mac re-grades for the pre-registered 6.4bp analysis (research/PREREG_64bp.md, amendments of 23 Dec 2026).

    # 1. every unit-consuming L child, on the registered cases and seeds, on this machine (no wall-clock cap binds)
    python scripts/eval/regrade_64bp.py mac --l-root ~/Downloads/L --out results/search64bp/L-mac --workers 4
    #    -> results/search64bp/L-mac/L-s<seed>/state.json, the same programs with the Mac grades; then
    python scripts/eval/analyze_64bp.py --l-root results/search64bp/L-mac
    # 2. each arm's best program per seed (within the first K children, K = L's child count) on fresh seed bases
    python scripts/eval/regrade_64bp.py fresh --l-root results/search64bp/L-mac --workers 4

    # 6.4bg's LG arm (research/PREREG_64bg.md): the same re-grade, arm LG, seeds 31-35 (the programs are 6.4bp-frame
    # strategies, graded by the same engine and cases)
    python scripts/eval/regrade_64bp.py mac --arm LG --seeds 31 32 33 34 35 --l-root ~/Downloads/LG \
        --out results/search64bg/LG-mac --workers 4

The L root holds L-s<seed>/state.json (or any folder below it with that name). Children are what analyze_64bp.py counts:
not the seed, not an island migrant copy, graded (at least one case, so it consumed units), in id order. Grading is
deterministic in units (the strategy RNG is seeded by the case seed, SEED_BASE + k), so a child whose Kaggle cases were
not time-capped should re-grade to the same value up to floating-point differences between CPUs; the script reports the
largest difference on uncapped children as a check. Run single-threaded BLAS: OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from medha.discovery.grading import Benchmark, Case, Grader  # noqa: E402
from medha.discovery.problems.signed_search import SignedSearch64b  # noqa: E402

SEEDS = (21, 22, 23, 24, 25)
FRESH_BASES = (9400, 10400, 11400)          # fixed in the 23 Dec amendment, never used before
FLOOR = 2e-6


def programs(state: dict) -> list[dict]:
    ps = state["programs"]
    return list(ps.values()) if isinstance(ps, dict) else ps


def graded_children(state: dict) -> list[dict]:
    """The children analyze_64bp.py counts, in id order."""
    ps = [p for p in programs(state) if p.get("patch") not in ("seed", "migrant") and p.get("parent") is not None]
    return [p for p in sorted(ps, key=lambda p: p["id"]) if (p.get("detail") or {}).get("cases")]


def find_runs(root: Path, arm: str, seeds=SEEDS) -> dict[int, Path]:
    out = {}
    for s in seeds:
        hits = sorted(root.rglob(f"{arm}-s{s}/state.json"))
        if hits:
            out[s] = hits[0]
    return out


def capped(p: dict) -> bool:
    return any((c.get("detail") or {}).get("time_capped") for c in (p.get("detail") or {}).get("cases") or [])


def grade(p: dict) -> float:
    """Minus the program's fitness = the mean final R_b over the graded cases (lower is better); inf if invalid."""
    f = p.get("fitness")
    return -f if isinstance(f, (int, float)) and math.isfinite(f) else math.inf


def grader(seed_base: int | None = None) -> Grader:
    prob = SignedSearch64b()
    bench = Benchmark(prob)
    if seed_base is not None:
        bench.cases = [Case(c.name, c.start, c.budget_s, seed_base + k, c.about, c.instance, c.adapt)
                       for k, c in enumerate(bench.cases)]
    return Grader(prob, bench)


def cmd_mac(a):
    runs = find_runs(Path(a.l_root).expanduser(), a.arm, tuple(a.seeds or SEEDS))
    if not runs:
        sys.exit(f"no {a.arm}-s<seed>/state.json under {a.l_root}")
    g = grader()
    out_root = Path(a.out)
    for s, path in runs.items():
        st = json.loads(path.read_text())
        kids = graded_children(st)[: a.limit or None]
        t0 = time.time()
        evs = g.grade_all([p["code"] for p in kids], workers=a.workers)
        new = copy.deepcopy(st)
        byid = {p["id"]: p for p in programs(new)}
        diffs, n_cap_k, n_cap_m = [], 0, 0
        for p, ev in zip(kids, evs):
            q = byid[p["id"]]
            mac = ev.score.value if ev.score.valid else -math.inf
            q["kaggle"] = {"fitness": p.get("fitness"), "detail": p.get("detail")}
            q["fitness"], q["detail"] = mac, dict(ev.score.detail or {}, cases=ev.cases)
            q["regraded"] = "mac"
            n_cap_k += capped(p)
            n_cap_m += capped(q)
            if not capped(p) and math.isfinite(grade(p)) and math.isfinite(grade(q)):
                diffs.append(abs(grade(p) - grade(q)))
        if a.limit:                                    # a partial re-grade keeps only the re-graded children
            keep = {p["id"] for p in kids} | {p["id"] for p in programs(new) if p.get("patch") == "seed"}
            ps = new["programs"]
            new["programs"] = ({k: v for k, v in ps.items() if v["id"] in keep} if isinstance(ps, dict)
                               else [v for v in ps if v["id"] in keep])
        dst = out_root / f"{a.arm}-s{s}" / "state.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(new))
        print(f"{a.arm}-s{s}: {len(kids)} children re-graded in {time.time() - t0:.0f} s; time-capped Kaggle {n_cap_k}, "
              f"Mac {n_cap_m}; uncapped |Kaggle - Mac| max {max(diffs, default=float('nan')):.2e} over {len(diffs)}"
              f" -> {dst}", flush=True)


def cmd_fresh(a):
    root, l_root = Path(a.root), (Path(a.l_root).expanduser() if a.l_root else None)
    arms = {arm: find_runs(root, arm) for arm in ("S", "M", "R")}
    if l_root:
        arms["L"] = find_runs(l_root, "L")
    graders = [grader(b) for b in FRESH_BASES]
    res = {}
    for s in (a.seeds or SEEDS):
        k = len(graded_children(json.loads(arms["L"][s].read_text()))) if s in arms.get("L", {}) else (a.match or None)
        for arm, runs in arms.items():
            if s not in runs:
                continue
            kids = graded_children(json.loads(runs[s].read_text()))[:k]
            if not kids:
                continue
            best = min(kids, key=grade)
            vals = []
            for gr in graders:
                ev = gr.grade_all([best["code"]], workers=a.workers)[0]
                vals.append(-ev.score.value if ev.score.valid else math.inf)
            fresh = sum(vals) / len(vals)
            res.setdefault(s, {})[arm] = {"program": best["id"], "grade": grade(best), "fresh": fresh, "per_base": vals}
            print(f"seed {s} {arm}: K={len(kids)} best program {best['id']} grade {grade(best):.7f} -> fresh "
                  f"{fresh:.7f} ({', '.join(f'{v:.7f}' for v in vals)})", flush=True)
    if arms.get("L"):
        wins = {s: all(r["L"]["fresh"] < r[c]["fresh"] - FLOOR for c in ("S", "M", "R") if c in r)
                for s, r in res.items() if "L" in r}
        n = sum(wins.values())
        print(f"fresh-seed robustness (L below S, M and R in >= 4 of 5 seeds): {n} of {len(wins)} -> "
              f"{'holds' if n >= 4 and len(wins) == 5 else ('does not hold' if len(wins) == 5 else 'incomplete')}")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mac", help="re-grade every L child on this machine")
    m.add_argument("--l-root", required=True)
    m.add_argument("--out", default=str(ROOT / "results" / "search64bp" / "L-mac"))
    m.add_argument("--workers", type=int, default=4)
    m.add_argument("--limit", type=int, default=0, help="only the first N children per run (a check)")
    m.add_argument("--arm", default="L", help="the arm's run-folder prefix: <arm>-s<seed> (6.4bg: LG)")
    m.add_argument("--seeds", type=int, nargs="*", default=None, help="the seeds (default: 6.4bp's 21-25)")
    m.set_defaults(fn=cmd_mac)
    f = sub.add_parser("fresh", help="each arm's best program per seed on the fresh seed bases")
    f.add_argument("--root", default=str(ROOT / "results" / "search64bp"))
    f.add_argument("--l-root", default="")
    f.add_argument("--match", type=int, default=0, help="K without an L arm (default: all children)")
    f.add_argument("--workers", type=int, default=3)
    f.add_argument("--out", default="")
    f.add_argument("--seeds", type=int, nargs="*", default=None, help="a subset of the seeds (a check)")
    f.set_defaults(fn=cmd_fresh)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
