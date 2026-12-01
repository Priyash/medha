"""Compare cac_scale_sim arms on the metrics used in research_notes/CAC at scale/simulation_results.md.

    python3 -I research/compare_cac_sim.py results/cac_scale_sim_v8 fp-c16 fp-c16-amp11 fp-c16-comp ...

Per arm (grammar world, seeds present for both the arm and `base`):
    late vs base  paired per-task difference in sealed solve over the last two generations, bootstrap 95% CI
    share         arm sealed solve / oracle sealed solve, per generation (seed means)
    coverage      usage coverage of the world's concepts by the library, mean over the last generation's cycles
    wake          wake compute in task-budgets;  overhead = all non-sealed compute in task-budgets
    composition   mean per-cycle promoted / screen-solved / admitted compositions (v15 arms)
    C2 slope      depth-cost slope: OLS of log(sealed cost) on hidden task depth, per generation (seed mean), and
                  its trend over generations (negative = reach getting cheaper as the world deepens)
    dream         dreaming compute in task-budgets (v16 arms; included in overhead)
"""

from __future__ import annotations

import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path


def load(d: Path, world: str):
    runs = defaultdict(dict)
    for f in d.glob(f"{world}__*__s*.json"):
        r = json.loads(f.read_text())
        if "cycles" in r:
            runs[r["arm"]][r["seed"]] = r
    return runs


def gen_solve(r, g):
    cs = [c for c in r["cycles"] if c["generation"] == g]
    return sum(c["sealed_solve"] for c in cs) / len(cs)


def late(r, G, k=2):
    return [x for c in r["cycles"] if c["generation"] >= G - k for x in c["sealed_solved"]]


def ols(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0


def depth_slopes(r, G):
    out = []
    for g in range(G):
        cs = [c for c in r["cycles"] if c["generation"] == g]
        d = [x for c in cs for x in c["sealed_depths"]]
        y = [math.log(max(1, x)) for c in cs for x in c["sealed_costs"]]
        out.append(ols(d, y))
    return out


def boot_ci(diffs, n=2000):
    rng = random.Random(0)
    m = sum(diffs) / len(diffs)
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n))
    return m, bs[int(0.025 * n)], bs[int(0.975 * n) - 1]


def main(d: str, arms: list[str], world: str = "grammar", oracle: str = "oracle") -> None:
    runs = load(Path(d), world)
    base, orc = runs.get("base", {}), runs.get(oracle, {})
    print("| arm | seeds | wake | dream | overhead | late vs base (95% CI) | share of oracle g0 … gL | coverage gL | "
          "C2 slope g0 → gL (trend) | composition |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for arm in arms:
        rs = runs.get(arm, {})
        seeds = sorted(s for s in rs if s in base)
        if not seeds:
            print(f"| {arm} | 0 | | | | | | | | |")
            continue
        r0 = rs[seeds[0]]
        G = max(c["generation"] for c in r0["cycles"]) + 1
        budget = r0["cfg"]["budget"]
        diffs = []
        for s in seeds:
            a, b = late(rs[s], G), late(base[s], G)
            if len(a) == len(b):
                diffs += [int(x) - int(y) for x, y in zip(a, b)]
        m, lo, hi = boot_ci(diffs)
        oseeds = [s for s in seeds if s in orc]
        share = []
        for g in range(G):                 # no oracle (iid world): report the solve rate itself
            num = sum(gen_solve(rs[s], g) for s in (oseeds or seeds)) / len(oseeds or seeds)
            den = sum(gen_solve(orc[s], g) for s in oseeds) / len(oseeds) if oseeds else 1.0
            share.append(num / den)
        cov = [c["coverage"]["usage"] for s in seeds for c in rs[s]["cycles"]
               if c["generation"] == G - 1 and c.get("coverage")] or [float("nan")]
        wake = sum(rs[s]["ledger"].get("wake", 0) for s in seeds) / len(seeds) / budget
        dream = sum(rs[s]["ledger"].get("dream", 0) for s in seeds) / len(seeds) / budget
        sl = [sum(depth_slopes(rs[s], G)[g] for s in seeds) / len(seeds) for g in range(G)]
        c2 = f"{sl[0]:.2f} → {sl[-1]:.2f} ({ols(list(range(G)), sl):+.3f}/gen)"
        over = sum(sum(v for k, v in rs[s]["ledger"].items() if k != "sealed") for s in seeds) / len(seeds) / budget
        cyc = [c for s in seeds for c in rs[s]["cycles"]]
        comp = ""
        if "composed_solved" in cyc[0]:
            comp = " / ".join(f"{sum(c[k] for c in cyc) / len(cyc):.2f}"
                              for k in ("composed_promoted", "composed_solved", "composed_admitted"))
        print(f"| {arm} | {len(seeds)} | {wake:,.0f} | {dream:,.0f} | {over:,.0f} | {m:+.3f} [{lo:+.3f}, {hi:+.3f}] | "
              f"{' '.join(f'{x:.2f}' for x in share)} | {sum(cov) / len(cov):.2f} | {c2} | {comp} |")


def paired(d: str, ref: str, arms: list[str], world: str = "grammar", k: int = 2) -> None:
    """Paired per-task difference in sealed solve over the last k generations, arm - ref (same seeds and sealed
    tasks: the sealed stream depends only on (seed, cycle))."""
    runs = load(Path(d), world)
    for arm in arms:
        seeds = sorted(set(runs.get(arm, {})) & set(runs.get(ref, {})))
        diffs = []
        for s in seeds:
            G = max(c["generation"] for c in runs[arm][s]["cycles"]) + 1
            a, b = late(runs[arm][s], G, k), late(runs[ref][s], G, k)
            if len(a) == len(b):
                diffs += [int(x) - int(y) for x, y in zip(a, b)]
        if diffs:
            m, lo, hi = boot_ci(diffs)
            print(f"{arm} - {ref} (last {k} generations, {len(seeds)} seeds): {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")


def trend(d: str, oracle: str, arms: list[str], world: str = "grammar", start: int = 5) -> None:
    """Is the share of the oracle still falling? Per seed: share_g = arm solve / oracle solve per generation; its OLS
    slope over generations start..G-1, and late (last 5) minus mid (start..start+4) share. Bootstrap CIs over seeds."""
    runs = load(Path(d), world)
    orc = runs.get(oracle, {})
    for arm in arms:
        seeds = sorted(set(runs.get(arm, {})) & set(orc))
        if not seeds:
            continue
        G = max(c["generation"] for c in runs[arm][seeds[0]]["cycles"]) + 1
        slopes, dl = [], []
        for s in seeds:
            sh = [gen_solve(runs[arm][s], g) / max(1e-9, gen_solve(orc[s], g)) for g in range(G)]
            slopes.append(ols(list(range(start, G)), sh[start:]))
            dl.append(sum(sh[-5:]) / 5 - sum(sh[start:start + 5]) / 5)

        def ci(v):
            rng = random.Random(0)
            bs = sorted(sum(rng.choice(v) for _ in v) / len(v) for _ in range(4000))
            return f"{sum(v) / len(v):+.4f} [{bs[100]:+.4f}, {bs[3899]:+.4f}]"
        print(f"{arm:16s} vs {oracle:14s} {len(seeds)} seeds  share slope g{start}-g{G - 1}: {ci(slopes)}/gen   "
              f"late5 - g{start}-{start + 4}: {ci(dl)}")


if __name__ == "__main__":
    if "--world" in sys.argv:              # --world iid (default grammar); must come right after the directory
        i = sys.argv.index("--world")
        W = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        main(sys.argv[1], sys.argv[2:], world=W) if sys.argv[2] not in ("--vs",) else \
            paired(sys.argv[1], sys.argv[3], sys.argv[4:], world=W)
        sys.exit()
    if sys.argv[2] == "--trend":           # --trend ORACLE ARMS
        trend(sys.argv[1], sys.argv[3], sys.argv[4:])
        sys.exit()
    if sys.argv[2] == "--vs":
        paired(sys.argv[1], sys.argv[3], sys.argv[4:])
    elif sys.argv[2] == "--oracle":          # share relative to another upper-bound arm
        main(sys.argv[1], sys.argv[4:], oracle=sys.argv[3])
    else:
        main(sys.argv[1], sys.argv[2:])
