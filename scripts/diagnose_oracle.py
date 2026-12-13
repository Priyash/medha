"""The oracle study: how far would perfect discovery of the world's routines lift the best search we have? (LEADS.md, 13 Dec)

    python scripts/diagnose_oracle.py results/diagnose --seeds 0 39 --out /tmp/oracle

cond-topk, with the library also handed the world's true routines read off the generator (a diagnostic, never a candidate):
  cond-topk-oracle6          the routines born in the last 6 cycles of growth, dropped as they age out
  cond-topk-oracle-all       every routine, the whole hierarchy (room for 256)
  cond-topk-oracle-all-free  the same with the ranking of symbols free (search_topk_fee 0)
and, from the same study, the prefix-closed search (applying a macro also tests every prefix of it against the goal):
  cond-topk-prefix             cond-topk with the prefix-closed search and the system's own library
  cond-topk-prefix-oracle-all  the same with the whole hierarchy handed over (the ceiling of that direction)
Deployed pass at the last cycle (`cap`), paired by seed with cond-topk on the seeds of the window; the pre-registered
readings Q1-Q6 and P1-P4 are evaluated mechanically (LEADS.md, "The oracle study", "Prefix-closed search"). Everything
else is reported as it comes.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import diagnose_report as dr  # noqa: E402
from ablate_report import bootstrap_ci  # noqa: E402

BASE, A6, ALL, FREE = "cond-topk", "cond-topk-oracle6", "cond-topk-oracle-all", "cond-topk-oracle-all-free"
PFX, PFXALL = "cond-topk-prefix", "cond-topk-prefix-oracle-all"
ARMS = (BASE, A6, ALL, FREE, PFX, PFXALL)
PAIRS = {"oracle6 - cond-topk": (A6, BASE), "all - cond-topk": (ALL, BASE), "all - oracle6": (ALL, A6),
         "free - all": (FREE, ALL), "prefix - cond-topk": (PFX, BASE), "prefix-all - all": (PFXALL, ALL),
         "prefix-all - cond-topk": (PFXALL, BASE)}
KEYS = ("cap", "cap_shallow", "cap_deep", "cover", "efficiency", "evals_total", "cap_big")
mean = dr.mean


def window(arms: dict, first: int, last: int) -> dict:
    return {a: {s: m for s, m in rows.items() if first <= s <= last} for a, rows in arms.items()}


def own(arms: dict, arm: str, key: str) -> dict | None:
    xs = [v for v in (dr.derived(m).get(key) for m in arms.get(arm, {}).values()) if v is not None]
    if len(xs) < 2:
        return None
    lo, hi = bootstrap_ci(xs)
    return {"n": len(xs), "mean": mean(xs), "ci": [lo, hi]}


def second_difference(arms: dict, a1: str, b1: str, a2: str, b2: str, key: str = "cap") -> dict | None:
    """(a1 - b1) - (a2 - b2) per seed present in all four arms: does the first gap exceed the second?"""
    rows = [arms.get(x, {}) for x in (a1, b1, a2, b2)]
    vals = []
    for s in sorted(set.intersection(*[set(r) for r in rows])):
        v = [dr.derived(r[s]).get(key) for r in rows]
        if None not in v:
            vals.append((v[0] - v[1]) - (v[2] - v[3]))
    if len(vals) < 2:
        return None
    lo, hi = bootstrap_ci(vals)
    return {"n": len(vals), "mean": mean(vals), "ci": [lo, hi]}


def judge(arms: dict) -> dict:
    res = {"pairs": {n: {k: dr.pair(arms, a, b, k) for k in KEYS} for n, (a, b) in PAIRS.items()},
           "cover": {a: own(arms, a, "cover") for a in ARMS},
           "cap": {a: own(arms, a, "cap") for a in ARMS},
           "own_gain": {a: own(arms, a, "cap_gain") for a in ARMS},
           "aligned_extra": second_difference(arms, PFXALL, ALL, PFX, BASE)}
    p, v = res["pairs"], {}

    def lift(name, bound):
        c = p[name]["cap"]
        return bool(c and c["mean"] >= bound and c["ci"][0] > 0)

    cov = res["cover"]
    if cov[ALL]:
        v["Q1: the manipulation works (cond-topk-oracle-all writes >= 90% of the test tasks in <= 4 symbols)"] = \
            bool(cov[ALL]["mean"] >= 0.90)
    if p["all - cond-topk"]["cap"]:
        v["Q2: perfect knowledge of the whole hierarchy lifts deployed pass by >= +0.15 (CI excluding 0)"] = \
            lift("all - cond-topk", 0.15)
    if p["oracle6 - cond-topk"]["cap"]:
        v["Q3: the newest routines alone lift it by >= +0.05 (CI excluding 0)"] = lift("oracle6 - cond-topk", 0.05)
    if p["all - oracle6"]["cap"]:
        v["Q4: the whole hierarchy beats the newest routines by >= +0.05 (CI excluding 0)"] = lift("all - oracle6", 0.05)
    if p["free - all"]["cap"]:
        v["Q5: free ranking adds >= +0.03 on top of the whole hierarchy (CI excluding 0)"] = lift("free - all", 0.03)
    gains = [res["own_gain"][a] for a in (A6, ALL, FREE) if res["own_gain"][a]]
    if gains:
        v["Q6: no compounding even so (own cycle-20 -> 40 change <= +0.05 in every oracle arm)"] = \
            bool(all(g["mean"] <= 0.05 for g in gains))
    if p["prefix - cond-topk"]["cap"]:
        v["P1: prefix-closed search lifts deployed pass on the system's own library by >= +0.03 (CI excluding 0)"] = \
            lift("prefix - cond-topk", 0.03)
    if p["prefix-all - all"]["cap"]:
        v["P2: ... and on top of the whole hierarchy by >= +0.03 (CI excluding 0)"] = lift("prefix-all - all", 0.03)
    if p["prefix-all - cond-topk"]["cap"]:
        v["P3: the ceiling of both (whole hierarchy + prefix-closed) lifts deployed pass by >= +0.20 (CI excluding 0)"] = \
            lift("prefix-all - cond-topk", 0.20)
    ae = res["aligned_extra"]
    if ae:
        v["P4: prefix closure gains more where the library is aligned to the routines (whole hierarchy) than on the "
          "system's own (CI of the second difference excluding 0)"] = bool(ae["mean"] > 0 and ae["ci"][0] > 0)
    res["verdicts"] = v
    return res


def _fmt(r: dict | None, scale: float = 1.0, nd: int = 3) -> str:
    if not r:
        return "n/a"
    s = f"{r['mean'] / scale:+.{nd}f} [{r['ci'][0] / scale:+.{nd}f}, {r['ci'][1] / scale:+.{nd}f}]"
    return s + (f", {r['wins']}/{r['losses']} (n={r['n']})" if "wins" in r else f" (n={r['n']})")


def report(res: dict, first: int, last: int) -> list[str]:
    out = [f"# The oracle study (seeds {first}-{last}; deployed pass at the last cycle, paired by seed)", "",
           "## Pre-registered readings", ""]
    out += [f"- {'HOLDS' if v else 'does not hold'}  {k}" for k, v in res["verdicts"].items()] or ["- (no arms)"]
    out += ["", "## Levels (mean over seeds)", "", "| arm | deployed pass | cover | own change 20 -> 40 |", "|---|---|---|---|"]
    for a in ARMS:
        c, v, g = res["cap"].get(a), res["cover"].get(a), res["own_gain"].get(a)
        cells = [f"{c['mean']:.3f}" if c else "n/a", f"{v['mean']:.3f}" if v else "n/a", f"{g['mean']:+.3f}" if g else "n/a"]
        out.append(f"| {a} | " + " | ".join(cells) + " |")
    out += ["", "## Paired differences", ""]
    for n, p in res["pairs"].items():
        if not p["cap"]:
            continue
        out += [f"- {n}: deployed pass {_fmt(p['cap'])}; cover {_fmt(p['cover'])}; efficiency {_fmt(p['efficiency'])}; "
                f"deep {_fmt(p['cap_deep'])}; at 4x budget {_fmt(p['cap_big'])}; evaluations (thousands) "
                f"{_fmt(p['evals_total'], 1000, 0)}"]
    if res.get("aligned_extra"):
        out += [f"- (prefix-all - all) - (prefix - cond-topk), deployed pass: {_fmt(res['aligned_extra'])}"]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--seeds", type=int, nargs=2, default=(0, 39), metavar=("FIRST", "LAST"))
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    res = judge(window(dr.load(a.folder), *a.seeds))
    lines = report(res, *a.seeds)
    print("\n".join(lines))
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "oracle.json").write_text(json.dumps(res, indent=1, default=float))
        (a.out / "oracle.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
