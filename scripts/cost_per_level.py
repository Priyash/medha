"""Cost per level: does what the system has learned make its NEXT level cheaper?  (13 Dec; research/UNBOUNDED.md)

    python scripts/cost_per_level.py results/diagnose --arms cond-topk no-knowledge --seeds 0 39 [--window 5]

"Unbounded self-improvement" cannot be shown by a curve that is still rising when the run stops. What can be measured
is the price of a level. Take a run's level as its running-maximum `reach` (the deepest depth it has mastered so far)
and its compute as the cumulative search evaluations. For a window of cycles,

    cost per level = (evaluations spent in the window) / (levels gained in the window)

(both averaged over seeds first, so a seed that gains nothing counts as expensive instead of dropping out). If what
the system learns compounds, this stays flat as the level rises: each rung costs about what the last one did. If it
rises, the system is paying more and more per level, and a fixed compute budget has a ceiling. The summary is the
slope of ln(cost per level) against the level (per level; positive = rising), with a bootstrap interval over seeds
and the number of levels over which the price doubles, and the horizon: the level up to which the price stays within
3x of its second-window value (a wall shows as a short horizon even when the early price was flat).

Honest limits, printed with the result: (1) the evaluations are all search evaluations of the run (learning and the
fixed measurement tasks; the measurement part is the same every cycle, so it scales every arm alike); (2) `reach` is
capped by the run's `max_depth`: a run at the cap has stopped for the world's reason, not its own, and is reported;
(3) a window that gains less than FLOOR levels is charged as if it gained FLOOR (its price is a lower bound);
(4) a slope over 4 to 8 windows of one run family is a description, not a law: nothing here extrapolates beyond the
levels the runs reached.
"""

import argparse
import json
import math
import random
import sys
from pathlib import Path

FLOOR = 0.05          # levels a window is charged for at least
BOOT = 2000
mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")  # noqa: E731


def load_runs(folder: Path, arm: str, lo: int, hi: int) -> list[dict]:
    runs = []
    for f in sorted(folder.glob(f"{arm}/s*.json")):
        m = json.loads(f.read_text())
        if m.get("arm") == arm and lo <= m["seed"] <= hi and "diag" in m:
            runs.append(m)
    return runs


def curves(m: dict) -> tuple[list[float], list[float]]:
    """(running-maximum reach, cumulative evaluations) at the end of each cycle."""
    reach, evals = m["reach"], [s["evals"] for s in m["diag"]["series"]]
    n = min(len(reach), len(evals))
    level, top = [], 0
    for r in reach[:n]:
        top = max(top, r)
        level.append(float(top))
    return level, [float(e) for e in evals[:n]]


def windows(n_cycles: int, width: int) -> list[tuple[int, int]]:
    """(start, end) cycle indices (0-based, end inclusive) of consecutive windows; the first starts at cycle 0 with
    level 0 and zero evaluations."""
    out, start = [], -1
    while start + width < n_cycles:
        out.append((start, start + width))
        start += width
    return out


def window_stats(runs: list[dict], width: int):
    """Per window: mean level at its end, mean levels gained, mean evaluations spent (over the runs)."""
    cs = [curves(m) for m in runs]
    n = min(len(c[0]) for c in cs)
    rows = []
    for a, b in windows(n, width):
        gain = [c[0][b] - (c[0][a] if a >= 0 else 0.0) for c in cs]
        spend = [c[1][b] - (c[1][a] if a >= 0 else 0.0) for c in cs]
        lvl = [c[0][b] for c in cs]
        rows.append({"cycles": (a + 2, b + 1), "level": mean(lvl), "gain": mean(gain), "spend": mean(spend)})
    return rows


def price(row: dict) -> float:
    return row["spend"] / max(row["gain"], FLOOR)


def slope(rows: list[dict], skip_first: bool = True) -> float | None:
    """Least-squares slope of ln(price) on the level. The first window is skipped by default: it starts from nothing
    (every system gains its first levels almost free)."""
    use = rows[1:] if skip_first else rows
    xs = [r["level"] for r in use]
    ys = [math.log(price(r)) for r in use]
    if len(use) < 3 or max(xs) - min(xs) < 1e-9:
        return None
    mx, my = mean(xs), mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx


def horizon(rows: list[dict], factor: float = 3.0) -> float | None:
    """The level at the end of the last window before the price first exceeds `factor` times the second window's price
    (the first window starts from nothing, so it is not the reference). None if the price never does: the run's price
    stayed within `factor` of that reference for as long as it ran."""
    if len(rows) < 3:
        return None
    ref = price(rows[1])
    for i in range(2, len(rows)):
        if price(rows[i]) > factor * ref:
            return rows[i - 1]["level"]
    return None


def boot_slope(runs: list[dict], width: int, seed: int = 0):
    rng = random.Random(seed)
    vals = []
    for _ in range(BOOT):
        pick = [runs[rng.randrange(len(runs))] for _ in runs]
        s = slope(window_stats(pick, width))
        if s is not None:
            vals.append(s)
    vals.sort()
    if len(vals) < BOOT // 2:
        return None, None
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals))]


def report(arm: str, runs: list[dict], width: int, max_depth: int | None) -> dict:
    rows = window_stats(runs, width)
    s = slope(rows)
    lo, hi = boot_slope(runs, width)
    finals = [curves(m)[0][-1] for m in runs]
    print(f"\n{arm}  ({len(runs)} seeds, {len(runs[0]['reach'])} cycles)")
    print(f"  {'cycles':>8} {'level':>6} {'gained':>7} {'evals(k)':>9} {'k-evals/level':>14}")
    for r in rows:
        capped = f"  [floor {FLOOR}]" if r["gain"] < FLOOR else ""
        print(f"  {r['cycles'][0]:>3}-{r['cycles'][1]:<4} {r['level']:6.1f} {r['gain']:7.2f} {r['spend'] / 1e3:9.1f}"
              f" {price(r) / 1e3:14.1f}{capped}")
    h3 = horizon(rows)
    out = {"arm": arm, "n": len(runs), "final_level": mean(finals), "slope": s, "slope_lo": lo, "slope_hi": hi,
           "horizon3": h3, "rows": rows}
    if s is None:
        print("  slope: not defined (fewer than 3 windows with a spread of levels)")
    else:
        dbl = math.log(2) / s if s > 1e-9 else float("inf")
        ci = "" if lo is None else f"  95% CI [{lo:+.3f}, {hi:+.3f}]"
        print(f"  ln(price) slope per level: {s:+.3f}{ci}   price doubles every {dbl:.1f} levels")
    if len(rows) >= 3:
        print("  price stays within 3x of its second-window value up to level "
              + (f"{h3:.1f}" if h3 is not None else f"{rows[-1]['level']:.1f} (never exceeded 3x: the whole run)"))
    if max_depth is not None:
        at_cap = sum(f >= max_depth for f in finals)
        if at_cap:
            print(f"  NOTE {at_cap}/{len(runs)} runs ended at the depth cap ({max_depth}): the world, not the system, stopped them")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--seeds", nargs=2, type=int, default=[0, 10 ** 9])
    ap.add_argument("--window", type=int, default=5, help="cycles per window")
    ap.add_argument("--max-depth", type=int, default=None, help="the runs' depth cap, to flag runs that hit it")
    ap.add_argument("--json", default=None, help="write the numbers here")
    args = ap.parse_args(argv)
    res = []
    for arm in args.arms:
        runs = load_runs(Path(args.folder), arm, *args.seeds)
        if not runs:
            print(f"\n{arm}: no runs in {args.folder} for seeds {args.seeds}", file=sys.stderr)
            continue
        res.append(report(arm, runs, args.window, args.max_depth))
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    main()
