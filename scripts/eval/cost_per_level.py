"""Cost per level: does what the system has learned make its NEXT level cheaper?  (13 Dec; research/UNBOUNDED.md)

    python scripts/eval/cost_per_level.py results/diagnose --arms cond-topk no-knowledge --seeds 0 39 [--window 5]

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

A second, independent test of "unbounded" borrowed from the long-term evolution experiment (Wiser, Ribeck & Lenski, Science
2013; Lenski et al. 2015): fit a BOUNDED law (hyperbola, level -> asymptote) and UNBOUNDED laws (power law, logarithm,
line) to the first half of the run and ask which predicts the second half. The E. coli fitness trajectory was
decelerating at every point, and only the unbounded power law predicted what came later. `--fit` does the same for the
level against cumulative evaluations; the split and the rule are fixed in research/UNBOUNDED.md before the confirmation.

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
# What a level is charged in. "search": the search channel's evaluations (the registered measure, UNBOUNDED.md section 4).
# "total": those plus the evaluations of the admission tests (13 Dec: 7-28k a cycle, as much as the search itself). "steps":
# the primitive steps the search ran (a macro is one evaluation and many steps). The last two exist only in runs made after 13 Dec.
COMPUTE = "search"
BOOT = 2000
mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")  # noqa: E731


def load_runs(folder: Path, arm: str, lo: int, hi: int) -> list[dict]:
    runs = []
    for f in sorted(folder.glob(f"{arm}/s*.json")):
        m = json.loads(f.read_text())
        if m.get("arm") == arm and lo <= m["seed"] <= hi and "diag" in m:
            runs.append(m)
    return runs


def spend(m: dict) -> list[float]:
    """Cumulative compute at the end of each cycle, in the unit COMPUTE names."""
    series = m["diag"]["series"]
    if COMPUTE == "steps":
        return [float(x.get("steps", 0)) for x in series]
    out, adm = [], 0
    for x in series:
        adm += x.get("admission_evals", 0) if COMPUTE == "total" else 0
        out.append(float(x["evals"] + adm))
    return out


def retention(runs: list[dict]) -> dict | None:
    """What the library still solves (Config.audit_every): each run's last audit, fresh tasks at depths spread over 1..reach.
    Returns the mean fraction solved, overall and in the shallower and the deeper half of the audited depths, or None."""
    allf, lo_f, hi_f = [], [], []
    for m in runs:
        audits = [x["audit"] for x in m["diag"]["series"] if x.get("audit")]
        if not audits:
            continue
        a = {int(d): v for d, v in audits[-1].items()}
        depths = sorted(a)
        half = depths[len(depths) // 2]
        solved, tried = sum(v[0] for v in a.values()), sum(v[1] for v in a.values())
        lo = [a[d] for d in depths if d < half] or [[0, 0]]
        hi = [a[d] for d in depths if d >= half]
        allf.append(solved / tried)
        lo_f.append(sum(v[0] for v in lo) / max(1, sum(v[1] for v in lo)))
        hi_f.append(sum(v[0] for v in hi) / max(1, sum(v[1] for v in hi)))
    if not allf:
        return None
    return {"n": len(allf), "all": mean(allf), "shallow_half": mean(lo_f), "deep_half": mean(hi_f)}


def last_audit_fraction(m: dict) -> float | None:
    """One run's last audit: the share of its fresh tasks the library solved (None if the run never audited)."""
    audits = [x["audit"] for x in m["diag"]["series"] if x.get("audit")]
    if not audits:
        return None
    solved, tried = sum(v[0] for v in audits[-1].values()), sum(v[1] for v in audits[-1].values())
    return solved / tried if tried else None


def curves(m: dict) -> tuple[list[float], list[float]]:
    """(running-maximum reach, cumulative evaluations) at the end of each cycle."""
    reach, evals = m["reach"], spend(m)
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


def classify(lo, hi, finals: list[float], max_depth: int | None = None) -> str:
    """The pre-registered rule of research/UNBOUNDED.md section 4, as code. CAPPED: more than half the runs ended at the
    depth cap (the world, not the system, stopped them). RISING: the slope's 95% interval lies above +0.05 per level.
    FLAT: its upper end is at most +0.05 and the final mean level is at least 12. INCONCLUSIVE: anything else."""
    if max_depth is not None and 2 * sum(f >= max_depth for f in finals) > len(finals):
        return "CAPPED"
    if lo is not None and lo > 0.05:
        return "RISING"
    if hi is not None and hi <= 0.05 and mean(finals) >= 12:
        return "FLAT"
    return "INCONCLUSIVE"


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


def mean_curve(runs: list[dict]) -> tuple[list[float], list[float]]:
    """Mean level and mean cumulative evaluations at the end of each cycle, over the runs."""
    cs = [curves(m) for m in runs]
    n = min(len(c[0]) for c in cs)
    return [mean([c[0][i] for c in cs]) for i in range(n)], [mean([c[1][i] for c in cs]) for i in range(n)]


def _fit_1d(us, ys):
    """Least-squares a in y = a u (closed form); returns (a, sum of squared error)."""
    uu = sum(u * u for u in us)
    a = sum(u * y for u, y in zip(us, ys)) / uu if uu > 0 else 0.0
    return a, sum((y - a * u) ** 2 for u, y in zip(us, ys))


def _grid(lo: float, hi: float, n: int) -> list[float]:
    return [math.exp(math.log(lo) + (math.log(hi) - math.log(lo)) * i / (n - 1)) for i in range(n)]


def fit_models(es: list[float], ls: list[float]) -> dict:
    """Fit the four laws to (cumulative evaluations, level) by least squares. Each returns a function E -> level.
    hyperbola  L = a E / (E + b)           BOUNDED (asymptote a)
    power law  L = (c E + 1)^p - 1, 0<p<=2  unbounded: p < 1 decelerating (the form Wiser et al. found for fitness), p > 1
                                            accelerating (a price that falls as the library compounds; added 13 Dec after the
                                            first hierarchy pilot, whose level-against-compute curve was convex)
    logarithm  L = a ln(1 + E / b)          unbounded, slower than any power
    line       L = a E                      unbounded, constant price"""
    top = max(es) if es else 1.0
    out = {}
    best = None
    for b in _grid(top * 1e-3, top * 30, 80):
        a, sse = _fit_1d([e / (e + b) for e in es], ls)
        if best is None or sse < best[0]:
            best = (sse, a, b)
    out["hyperbola"] = (lambda a, b: lambda e: a * e / (e + b))(best[1], best[2])
    best = None
    for p in [0.05 * k for k in range(1, 41)]:
        for c in _grid(1e-2 / top, 1e3 / top, 80):
            sse = sum(((c * e + 1) ** p - 1 - l) ** 2 for e, l in zip(es, ls))
            if best is None or sse < best[0]:
                best = (sse, p, c)
    out["power"] = (lambda p, c: lambda e: (c * e + 1) ** p - 1)(best[1], best[2])
    best = None
    for b in _grid(top * 1e-3, top * 30, 80):
        a, sse = _fit_1d([math.log1p(e / b) for e in es], ls)
        if best is None or sse < best[0]:
            best = (sse, a, b)
    out["log"] = (lambda a, b: lambda e: a * math.log1p(e / b))(best[1], best[2])
    a, _ = _fit_1d(es, ls)
    out["line"] = lambda e, a=a: a * e
    return out


def wiser_test(runs: list[dict], split: float = 0.5, boots: int = 300, seed: int = 3) -> dict | None:
    """Fit on the first `split` of the cycles, predict the rest (Wiser et al. 2013). Reports each law's held-out RMSE, the
    best unbounded law against the hyperbola, a bootstrap interval over seeds for (hyperbola RMSE - best unbounded RMSE),
    and each law's level at 2x and 10x the run's compute (extrapolations: the model's, not data)."""
    if len(runs) < 3:
        return None
    ls, es = mean_curve(runs)
    k = int(len(ls) * split)
    if k < 6 or len(ls) - k < 6:
        return None

    def heldout(lv, ev):
        fits = fit_models(ev[:k], lv[:k])
        return {n: math.sqrt(mean([(f(e) - l) ** 2 for e, l in zip(ev[k:], lv[k:])])) for n, f in fits.items()}, fits

    rm, fits = heldout(ls, es)
    best_unb = min(("power", "log", "line"), key=lambda n: rm[n])
    diffs, rng = [], random.Random(seed)
    for _ in range(boots):
        pick = [runs[rng.randrange(len(runs))] for _ in runs]
        bl, be = mean_curve(pick)
        r, _f = heldout(bl, be)
        diffs.append(r["hyperbola"] - min(r["power"], r["log"], r["line"]))
    diffs.sort()
    lo, hi = diffs[int(0.025 * len(diffs))], diffs[int(0.975 * len(diffs))]
    gain = (rm["hyperbola"] - rm[best_unb]) / max(rm["hyperbola"], 1e-9)
    if gain > 0.10 and lo > 0:
        verdict = "UNBOUNDED"
    elif gain < -0.10 and hi < 0:
        verdict = "BOUNDED"
    else:
        verdict = "UNDECIDED"
    top = es[-1]
    return {"split_cycle": k, "rmse": rm, "best_unbounded": best_unb, "gain": gain, "diff_lo": lo, "diff_hi": hi,
            "verdict": verdict, "final_level": ls[-1],
            "at_2x": {n: f(2 * top) for n, f in fit_models(es, ls).items()},
            "at_10x": {n: f(10 * top) for n, f in fit_models(es, ls).items()}}


def contrast(a: list[dict], b: list[dict], width: int, boots: int = BOOT, seed: int = 1) -> dict | None:
    """Paired by seed, A minus B: the difference of final levels, and of the slopes of ln(price) on level, each with a
    bootstrap 95% interval over the seeds both arms have. A positive level difference means A climbed higher."""
    sa, sb = {m["seed"]: m for m in a}, {m["seed"]: m for m in b}
    common = sorted(set(sa) & set(sb))
    if len(common) < 3:
        return None
    pairs = [(sa[k], sb[k]) for k in common]
    dl = [curves(x)[0][-1] - curves(y)[0][-1] for x, y in pairs]
    rng, lv, sl = random.Random(seed), [], []
    for _ in range(boots):
        pick = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        lv.append(mean([curves(x)[0][-1] - curves(y)[0][-1] for x, y in pick]))
        u, v = slope(window_stats([x for x, _ in pick], width)), slope(window_stats([y for _, y in pick], width))
        if u is not None and v is not None:
            sl.append(u - v)
    lv.sort()
    sl.sort()
    q = lambda xs, f: xs[min(len(xs) - 1, int(f * len(xs)))]  # noqa: E731
    su, sv = slope(window_stats([x for x, _ in pairs], width)), slope(window_stats([y for _, y in pairs], width))
    # what the last audit still solves (13 Dec, section 16): the paired difference over the seeds both arms audited. Its own
    # random stream, so the intervals above are exactly what they were before this was added.
    ra = {k: last_audit_fraction(sa[k]) for k in common}
    rb = {k: last_audit_fraction(sb[k]) for k in common}
    both = [k for k in common if ra[k] is not None and rb[k] is not None]
    rd = rlo = rhi = None
    if len(both) >= 3:
        d = [ra[k] - rb[k] for k in both]
        rr = random.Random(seed + 7)
        bs = sorted(mean([d[rr.randrange(len(d))] for _ in d]) for _ in range(boots))
        rd, rlo, rhi = mean(d), q(bs, 0.025), q(bs, 0.975)
    return {"n": len(common), "level_diff": mean(dl), "level_lo": q(lv, 0.025), "level_hi": q(lv, 0.975),
            "slope_diff": (su - sv) if su is not None and sv is not None else None,
            "slope_lo": q(sl, 0.025) if len(sl) > boots // 2 else None,
            "slope_hi": q(sl, 0.975) if len(sl) > boots // 2 else None,
            "retention_diff": rd, "retention_lo": rlo, "retention_hi": rhi}


def report(arm: str, runs: list[dict], width: int, max_depth: int | None, fit: bool = False) -> dict:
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
    stalled = sum(r["gain"] < FLOOR for r in rows[1:])
    cls = classify(lo, hi, finals, max_depth)
    out = {"arm": arm, "n": len(runs), "final_level": mean(finals), "slope": s, "slope_lo": lo, "slope_hi": hi,
           "horizon3": h3, "stalled_windows": stalled, "class": cls, "rows": rows}
    if s is None:
        print("  slope: not defined (fewer than 3 windows with a spread of levels)")
    else:
        dbl = math.log(2) / s if s > 1e-9 else float("inf")
        ci = "" if lo is None else f"  95% CI [{lo:+.3f}, {hi:+.3f}]"
        print(f"  ln(price) slope per level: {s:+.3f}{ci}   price doubles every {dbl:.1f} levels")
    if len(rows) >= 3:
        print("  price stays within 3x of its second-window value up to level "
              + (f"{h3:.1f}" if h3 is not None else f"{rows[-1]['level']:.1f} (never exceeded 3x: the whole run)"))
    if stalled:
        print(f"  {stalled} of {len(rows) - 1} later windows gained less than {FLOOR} levels: their price is only bounded"
              f" from below, so a slope across them describes the stall as much as the cost")
    print(f"  class (research/UNBOUNDED.md section 4): {cls}")
    if fit:
        w = wiser_test(runs)
        out["wiser"] = w
        if w is None:
            print("  bounded-vs-unbounded fit: too few seeds or cycles")
        else:
            r = w["rmse"]
            print(f"  fit on cycles 1-{w['split_cycle']}, predict the rest: held-out RMSE (levels) hyperbola {r['hyperbola']:.2f}"
                  f" | power {r['power']:.2f} | log {r['log']:.2f} | line {r['line']:.2f}")
            print(f"  -> {w['verdict']} (best unbounded law: {w['best_unbounded']}, {100 * w['gain']:+.0f}% RMSE vs the hyperbola,"
                  f" interval of the difference [{w['diff_lo']:+.2f}, {w['diff_hi']:+.2f}])")
            print("  levels at 2x / 10x this run's compute, by law (extrapolation): "
                  + "; ".join(f"{n} {w['at_2x'][n]:.0f} / {w['at_10x'][n]:.0f}" for n in ("hyperbola", "power", "log", "line")))
    ret = retention(runs)
    out["retention"] = ret
    if ret is not None:
        print(f"  retention audit (last audit of {ret['n']} runs, fresh tasks over depths 1..reach): solves {ret['all']:.2f} of them"
              f"  [shallower half {ret['shallow_half']:.2f}, deeper half {ret['deep_half']:.2f}]")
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
    ap.add_argument("--contrast", nargs="*", default=[], metavar="A:B",
                    help="pairs 'A:B' of arms (A minus B, paired by seed): final level and slope differences")
    ap.add_argument("--fit", action="store_true", help="bounded-vs-unbounded fit on the first half, predict the second")
    ap.add_argument("--compute", choices=("search", "total", "steps"), default="search",
                    help="what a level is charged in: search evaluations (registered), plus admission tests, or primitive steps")
    ap.add_argument("--json", default=None, help="write the numbers here")
    args = ap.parse_args(argv)
    global COMPUTE
    COMPUTE = args.compute
    res, loaded = [], {}
    for arm in args.arms:
        runs = load_runs(Path(args.folder), arm, *args.seeds)
        if not runs:
            print(f"\n{arm}: no runs in {args.folder} for seeds {args.seeds}", file=sys.stderr)
            continue
        loaded[arm] = runs
        res.append(report(arm, runs, args.window, args.max_depth, args.fit))
    cons = []
    for pair in args.contrast:
        a, _, b = pair.partition(":")
        if a not in loaded or b not in loaded:
            continue
        c = contrast(loaded[a], loaded[b], args.window)
        if c is None:
            continue
        cons.append({"a": a, "b": b, **c})
        sl = ("" if c["slope_diff"] is None else
              f"; slope {c['slope_diff']:+.3f}" + ("" if c["slope_lo"] is None else f" [{c['slope_lo']:+.3f}, {c['slope_hi']:+.3f}]"))
        rt = ("" if c["retention_diff"] is None else
              f"; last audit {c['retention_diff']:+.2f} [{c['retention_lo']:+.2f}, {c['retention_hi']:+.2f}]")
        print(f"\n{a} minus {b} ({c['n']} seeds, paired): final level {c['level_diff']:+.2f} "
              f"[{c['level_lo']:+.2f}, {c['level_hi']:+.2f}]{sl}{rt}")
    if args.json:
        Path(args.json).write_text(json.dumps({"arms": res, "contrasts": cons}, indent=1))
    return res


if __name__ == "__main__":
    main()
