"""Does anything still grow? The fixed-world curves of long runs (scripts/run/diagnose_leads.py, 80 cycles).

    python scripts/eval/diagnose_long.py results/diagnose-long --out results/diagnose-long/report [--seeds 100 139]

The loop's own world keeps moving, so the deployed pass rate on "the world as it is now" is stationary almost by
construction (LEADS.md, the 13 Dec diagnosis). Compounding shows, if anywhere, on a world held fixed: the system of a
later cycle meets the world of an earlier snapshot, and if it does better than the system of the earlier cycle it has
kept learning about that world.

  g1, g2     the growth of a fixed world A over the two blocks after the middle snapshot, pass(system of the later
             cycle, world A) - pass(system of the earlier), averaged over the worlds A of the two earliest snapshots
             (in an 80-cycle run, whose snapshots are 20, 40, 60, 80: the worlds of 20 and 40; g1 is 40 -> 60 and g2
             is 60 -> 80)
  L          g1 + g2, a seed's late growth on a fixed world
  A          g2 - g1: positive means the growth is speeding up, negative that it is slowing down
  cap        pass of the last system on the world of that cycle (the moving world), and its change from the middle

Per arm, the mean over seeds of g1, g2, L, A and cap with a bootstrap 95% CI, and the paired difference from the
reference. The pre-registered readings (LEADS.md, "Pre-registered predictions for the long horizon") are evaluated
mechanically and written to long.json; they are the only verdicts here.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from medha.stats import bootstrap_ci, sign_flip_p  # noqa: E402

REFERENCE = "reference"
CAP_ARM, CAPPED_ARM = "cond-topk-mdl-cap256", "cond-topk-mdl"    # the library-cap control (LEADS.md, K1-K4)
STEP = 0.03            # the size of an effect worth the name, the pre-registered bound of L1-L4
mean = lambda xs: sum(xs) / len(xs) if xs else None  # noqa: E731


def load(folder: Path, seeds: tuple[int, int] | None = None) -> dict[str, dict[int, dict]]:
    arms: dict[str, dict[int, dict]] = {}
    for f in folder.glob("*/s*.json"):
        m = json.loads(f.read_text())
        if "diag" not in m or (seeds and not seeds[0] <= m["seed"] <= seeds[1]):
            continue
        arms.setdefault(m["arm"], {})[m["seed"]] = m
    return arms


def grid(m: dict) -> dict[tuple[int, int], float]:
    """(cycle of the system, cycle of the world) -> pass rate over the tasks tried."""
    return {(r["t"], r["age"]): sum(r["pass"]) / len(r["pass"]) for r in m["diag"]["capability"] if r["pass"]}


def measures(m: dict) -> dict | None:
    snaps = sorted(m["diag"]["snaps"])
    if len(snaps) < 4:
        return None
    mid, nxt, last, worlds = snaps[1], snaps[2], snaps[3], snaps[:2]
    g = grid(m)
    need = [(t, a) for a in worlds for t in (mid, nxt, last)] + [(last, last), (mid, mid)]
    if any(k not in g for k in need):
        return None
    g1 = sum(g[(nxt, a)] - g[(mid, a)] for a in worlds) / len(worlds)
    g2 = sum(g[(last, a)] - g[(nxt, a)] for a in worlds) / len(worlds)
    out = {"g1": g1, "g2": g2, "L": g1 + g2, "A": g2 - g1, "cap": g[(last, last)], "cap_mid": g[(mid, mid)],
           "cap_gain": g[(last, last)] - g[(mid, mid)], "mid": mid, "next": nxt, "last": last, "worlds": worlds}
    for k in ("library", "search_evals"):
        if k in m and isinstance(m[k], (int, float)):
            out[k] = m[k]
    return out


def summary(d: list[float]) -> dict:
    lo, hi = bootstrap_ci(d)
    return {"n": len(d), "mean": mean(d), "ci": [lo, hi], "p": sign_flip_p(d),
            "wins": sum(x > 0 for x in d), "losses": sum(x < 0 for x in d)}


def analyse(arms: dict[str, dict[int, dict]]) -> dict:
    per = {a: {s: measures(m) for s, m in runs.items()} for a, runs in arms.items()}
    per = {a: {s: v for s, v in runs.items() if v} for a, runs in per.items()}
    out: dict = {"arms": {}, "paired": {}}
    for a, runs in per.items():
        if not runs:
            continue
        any_run = next(iter(runs.values()))
        out["arms"][a] = {"n": len(runs), **{k: any_run[k] for k in ("mid", "next", "last", "worlds")},
                          **{k: summary([r[k] for r in runs.values()]) for k in ("g1", "g2", "L", "A", "cap", "cap_gain")}}
    ref = per.get(REFERENCE, {})
    for a, runs in per.items():
        if a == REFERENCE:
            continue
        common = sorted(set(runs) & set(ref))
        if len(common) >= 2:
            out["paired"][a] = {k: summary([runs[s][k] - ref[s][k] for s in common])
                                for k in ("g1", "g2", "L", "A", "cap", "cap_gain")}
    out["verdicts"] = verdicts(out)
    out["cap_control"] = cap_control(arms, per)
    return out


def cap_control(arms: dict, per: dict) -> dict | None:
    """K1-K4 of LEADS.md ("A confound in H3 ..."): cond-topk-mdl with room for 256 macros against the same arm at 64,
    paired by seed. Exploratory; H1-H5 are not touched by it."""
    if CAP_ARM not in per or CAPPED_ARM not in per:
        return None
    common = sorted(set(per[CAP_ARM]) & set(per[CAPPED_ARM]))
    if len(common) < 2:
        return None
    last = per[CAP_ARM][common[0]]["last"]
    lib = [arms[CAP_ARM][s]["diag"]["series"][last - 1]["library"] for s in common]
    lib_capped = [arms[CAPPED_ARM][s]["diag"]["series"][last - 1]["library"] for s in common]
    evals = [arms[CAP_ARM][s]["diag"]["total_evals"] - arms[CAPPED_ARM][s]["diag"]["total_evals"] for s in common]
    diff = {k: summary([per[CAP_ARM][s][k] - per[CAPPED_ARM][s][k] for s in common]) for k in ("g2", "L", "A", "cap")}
    diff["evals"] = summary(evals)
    out = {"n": len(common), "last": last, "library": mean(lib), "library_capped": mean(lib_capped),
           "share_over_64": mean([int(x > 64) for x in lib]), "diff": diff}
    out["verdicts"] = {
        "K1: the cap is lifted (library > 64 in >= 90% of seeds, >= 100 on average)":
            bool(out["share_over_64"] >= 0.9 and out["library"] >= 100),
        "K2: the level on the moving world is within +-0.05 of the capped arm's": bool(abs(diff["cap"]["mean"]) < 0.05),
        "K3: L does not exceed the capped arm's by >= 0.03": bool(diff["L"]["mean"] < STEP),
        "K4: more evaluations than the capped arm": bool(diff["evals"]["mean"] > 0)}
    return out


def verdicts(out: dict) -> dict:
    """The pre-registered readings of the long horizon (LEADS.md). An arm that was not run has no entry."""
    arms, paired = out["arms"], out["paired"]
    v: dict = {}
    for a, r in arms.items():
        v[f"{a}: g1 > 0"] = bool(r["g1"]["ci"][0] > 0)                  # H1: the loop still learns on a fixed world
        v[f"{a}: g2 > 0"] = bool(r["g2"]["ci"][0] > 0)
        v[f"{a}: speeding up (A > 0)"] = bool(r["A"]["ci"][0] > 0)       # H2 is the negation
    mdl = paired.get("cond-topk-mdl", {}).get("L")
    if mdl:
        v["H3: cond-topk-mdl's L exceeds the reference's by >= 0.03"] = bool(mdl["mean"] >= STEP and mdl["ci"][0] > 0)
    ck = paired.get("cond-topk", {}).get("cap")
    if ck:
        v["H4: cond-topk's lift on the moving world persists (>= 0.05)"] = bool(ck["mean"] >= 0.05 and ck["ci"][0] > 0)
    return v


def fmt(s: dict | None, nd: int = 3) -> str:
    return "n/a" if not s else f"{s['mean']:+.{nd}f} [{s['ci'][0]:+.{nd}f}, {s['ci'][1]:+.{nd}f}]"


def report(out: dict) -> list[str]:
    arms = out["arms"]
    if not arms:
        return ["No runs with four snapshots found."]
    first = next(iter(arms.values()))
    mid, nxt, last, worlds = first["mid"], first["next"], first["last"], first["worlds"]
    lines = [f"# Growth on a fixed world, cycles {mid} -> {nxt} (g1) and {nxt} -> {last} (g2)", "",
             f"Worlds of cycles {worlds[0]} and {worlds[1]}, averaged. Mean over seeds [95% bootstrap CI]. L = g1 + g2, "
             "A = g2 - g1.", "",
             f"| arm | seeds | g1 | g2 | L | A | cap at {last} | cap {last} - cap {mid} |", "|---|---|---|---|---|---|---|---|"]
    for a, r in arms.items():
        lines.append(f"| {a} | {r['n']} | {fmt(r['g1'])} | {fmt(r['g2'])} | {fmt(r['L'])} | {fmt(r['A'])} | "
                     f"{r['cap']['mean']:.3f} | {fmt(r['cap_gain'])} |")
    if out["paired"]:
        lines += ["", f"## Paired difference from the {REFERENCE} (same seeds)", "",
                  f"| arm | g2 | L | A | cap at {last} |", "|---|---|---|---|---|"]
        for a, p in out["paired"].items():
            lines.append(f"| {a} | {fmt(p['g2'])} | {fmt(p['L'])}, {p['L']['wins']}/{p['L']['losses']} | {fmt(p['A'])} | "
                         f"{fmt(p['cap'])}, p {p['cap']['p']:.3f}, {p['cap']['wins']}/{p['cap']['losses']} |")
    if out["verdicts"]:
        lines += ["", "## The pre-registered readings", ""]
        lines += [f"- {k}: {'HOLDS' if v else 'does not hold'}" for k, v in out["verdicts"].items()]
    cc = out.get("cap_control")
    if cc:
        d = cc["diff"]
        lines += ["", f"## The library cap: {CAP_ARM} minus {CAPPED_ARM} ({cc['n']} seeds, exploratory)", "",
                  f"- library at cycle {cc['last']}: {cc['library']:.1f} against {cc['library_capped']:.1f}; "
                  f"over 64 in {cc['share_over_64']:.0%} of seeds",
                  f"- deployed pass on the moving world at cycle {cc['last']}: {fmt(d['cap'])}",
                  f"- g2 {fmt(d['g2'])}; L {fmt(d['L'])}; A {fmt(d['A'])}",
                  f"- evaluations: {d['evals']['mean'] / 1000:+.0f}k "
                  f"[{d['evals']['ci'][0] / 1000:+.0f}k, {d['evals']['ci'][1] / 1000:+.0f}k]", ""]
        lines += [f"- {k}: {'HOLDS' if v else 'does not hold'}" for k, v in cc["verdicts"].items()]
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs=2, default=None, metavar=("FIRST", "LAST"))
    a = ap.parse_args()
    out = analyse(load(a.folder, tuple(a.seeds) if a.seeds else None))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "long.json").write_text(json.dumps(out, indent=1))
    (a.out / "report.md").write_text("\n".join(report(out)) + "\n")
    print("\n".join(report(out)))


if __name__ == "__main__":
    main()
