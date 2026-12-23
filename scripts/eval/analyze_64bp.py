"""The pre-registered 6.4bp analysis (research/PREREG_64bp.md, amended 22 Dec 2026), reusable when the L arm arrives.

    python scripts/eval/analyze_64bp.py                         # S/M/R seeds 21-25 (and L if present)
    python scripts/eval/analyze_64bp.py --l-root DIR            # L runs in DIR/L-s<seed>/ (the Kaggle outputs)
    python scripts/eval/analyze_64bp.py --match 48              # compare at a fixed program count instead of L's

Per arm and seed: the best grade (minus the mean final R_b over the 3 graded cases) within the first K graded children
(K = the L run's child count for that seed, else --match, else all), and the ESCAPE share: a child escapes if on any
graded case its final R_b is more than TAU = 1e-4 below that case's converged start (the engine's per-case "gain").
H1 (primary): L's best grade beats each of S, M and R by more than the noise floor (2e-6) in >= 4 of 5 seeds.
Secondary: escape share of L vs M and vs R, per seed one-sided Fisher exact, pooled one-sided CMH (stratified by seed),
Wilson 95% intervals, pooled Mantel-Haenszel odds ratio. S is reported, not tested.

Children are the programs that consumed optimiser units: island "migrant" copies (a zero-cost duplicate of an island's
best program, eval_seconds 0) and children rejected before grading (no graded cases, 0 units) are excluded, so equal K
means equal optimiser compute (amendment of 23 Dec 2026, before any L output was seen). Children with a time-capped case
are counted and reported. The run-level secondary (amendment of 23 Dec): one-sided sign test over the 5 seeds of
"L's escape share > R's", alpha 0.05, one pre-specified comparison (corrected 23 Dec: with 5 seeds the smallest p is
1/32, which Holm over two comparisons could never accept; L vs M is reported, not tested); the per-seed
Fisher and pooled CMH tests treat children as independent although they share lineages, so they are descriptive only.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from scipy.stats import fisher_exact, norm

ROOT = Path(__file__).resolve().parents[2]
SEEDS = (21, 22, 23, 24, 25)
TAU, FLOOR = 1e-4, 2e-6


def children(run: Path):
    s = json.loads((run / "state.json").read_text())
    ps = s["programs"]
    ps = list(ps.values()) if isinstance(ps, dict) else ps
    ps = sorted((p for p in ps if p.get("patch") not in ("seed", "migrant") and p.get("parent") is not None),
                key=lambda p: p["id"])
    out = []
    for p in ps:
        cases = (p.get("detail") or {}).get("cases") or []
        if not cases:                                       # rejected before grading: consumed no units
            continue
        ok = bool(cases) and all(c.get("valid") for c in cases) and math.isfinite(p.get("fitness", -math.inf))
        grade = -p["fitness"] if ok else math.inf          # minus the grade = mean final R_b (lower is better)
        esc = ok and any((c.get("detail") or {}).get("gain", 0.0) > TAU for c in cases)
        capped = any((c.get("detail") or {}).get("time_capped") for c in cases)
        out.append((grade, esc, capped))
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def cmh(tables):
    """One-sided CMH test (L more escapes) and the MH odds ratio; tables = [(a, b, c, d)] with a = L escapes."""
    num = var = orn = ord_ = 0.0
    for a, b, c, d in tables:
        n = a + b + c + d
        if n < 2:
            continue
        e = (a + b) * (a + c) / n
        v = (a + b) * (c + d) * (a + c) * (b + d) / (n * n * (n - 1))
        num += a - e
        var += v
        orn += a * d / n
        ord_ += b * c / n
    z = num / math.sqrt(var) if var > 0 else float("nan")
    return 1 - norm.cdf(z), (orn / ord_ if ord_ > 0 else float("inf"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(ROOT / "results" / "search64bp"))
    ap.add_argument("--l-root", default="")
    ap.add_argument("--match", type=int, default=0)
    a = ap.parse_args()
    arms = {}
    for arm in ("S", "M", "R", "L"):
        base = Path(a.l_root) if (arm == "L" and a.l_root) else Path(a.root)
        for s in SEEDS:
            run = base / f"{arm}-s{s}"
            if (run / "state.json").exists():
                arms.setdefault(arm, {})[s] = children(run)
    print("children per run:", {arm: {s: len(v) for s, v in d.items()} for arm, d in arms.items()})
    h1_wins = {}
    tables = {"M": [], "R": []}
    for s in SEEDS:
        k = len(arms["L"][s]) if "L" in arms and s in arms["L"] else (a.match or None)
        row = {}
        for arm, d in arms.items():
            if s not in d:
                continue
            xs = d[s][:k] if k else d[s]
            best = min((g for g, _, _ in xs), default=math.inf)
            e = sum(1 for _, esc, _ in xs if esc)
            ncap = sum(1 for _, _, cap in xs if cap)
            lo, hi = wilson(e, len(xs))
            row[arm] = (best, e, len(xs))
            print(f"seed {s} {arm}: K={len(xs):3d} best grade {best:.7f}  escapes {e}/{len(xs)} "
                  f"({e / max(len(xs), 1):.3f}, Wilson {lo:.3f}-{hi:.3f}); time-capped {ncap}")
        if "L" in row:
            lb, le, ln = row["L"]
            h1_wins[s] = all(lb < row[c][0] - FLOOR for c in ("S", "M", "R") if c in row)
            for c in ("M", "R"):
                if c in row:
                    _, ce, cn = row[c]
                    t = (le, ln - le, ce, cn - ce)
                    tables[c].append(t)
                    p = fisher_exact([[le, ln - le], [ce, cn - ce]], alternative="greater")[1]
                    print(f"   L vs {c}: escapes {le}/{ln} vs {ce}/{cn}, one-sided Fisher p = {p:.3g} (descriptive)")
    if h1_wins:
        n_win = sum(h1_wins.values())
        print(f"H1 (L below S, M and R by > {FLOOR:g} in >= 4 of 5 seeds): {n_win} of {len(h1_wins)} -> "
              f"{'PASS' if n_win >= 4 and len(h1_wins) == 5 else ('FAIL' if len(h1_wins) == 5 else 'incomplete')}")
        signp = {}
        for c, ts in tables.items():
            if ts:
                p, orr = cmh(ts)
                print(f"L vs {c}: pooled one-sided CMH p = {p:.3g}, MH odds ratio {orr:.2f} (descriptive)")
                wins = sum(1 for a_, b_, c_, d_ in ts if a_ / max(a_ + b_, 1) > c_ / max(c_ + d_, 1))
                signp[c] = sum(math.comb(len(ts), j) for j in range(wins, len(ts) + 1)) / 2 ** len(ts)
                print(f"Secondary (run level), L vs {c}: L's escape share higher in {wins} of {len(ts)} seeds, "
                      f"one-sided sign test p = {signp[c]:.3g}")
        if "R" in signp:
            p = signp["R"]
            print(f"Secondary (pre-specified, L vs R): sign test p = {p:.3g} vs alpha 0.05 -> "
                  f"{'PASS' if p <= 0.05 and len(tables['R']) == 5 else 'FAIL' if len(tables['R']) == 5 else 'incomplete'}")
    else:
        print("L arm not present: H1 and the secondary test are pending (controls summarised above).")


if __name__ == "__main__":
    main()
