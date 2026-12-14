"""The pre-registered confirmation of the cond-topk lift, judged by code (LEADS.md, "Pre-registered confirmation of the lift").

    python scripts/analysis/diagnose_confirm.py results/diagnose --seeds 60 99 --out /tmp/confirm

The folder is the `study=diagnose` output (the workflow merges the confirmation's seeds beside seeds 0-39, so the
window matters: the exploratory seeds must not be in the test). cond-topk against the reference, paired by seed, on
the seeds of the window only:

  C1 (the verdict)  deployed pass at the last cycle: mean difference >= +0.05 and the 95% bootstrap CI excludes 0
  C2                cond-topk uses at least 10% fewer evaluations (wake + eval): mean evals <= 0.90 x the reference's
  C3                no compounding: cond-topk's own change of deployed pass from cycle 20 to the last is <= +0.05, and
                    so is its paired difference from the reference's change
  C4                the lift at 4x the search budget is smaller than the lift at the fixed budget

Everything else it prints (crash cycles, cover, efficiency, shallow and deep pass, deployed reach, library size) is
reported as it comes and gates nothing. Statistics are those of diagnose_report: paired by seed, bootstrap CI, sign-flip p.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'eval'))
import diagnose_report as dr  # noqa: E402
from medha.stats import bootstrap_ci  # noqa: E402

ARM, REFERENCE = "cond-topk", "reference"
LIFT = 0.05             # C1: the smallest lift worth the name
SAVING = 0.10           # C2: the share of evaluations it must save
CREEP = 0.05            # C3: the most it may keep gaining after cycle 20
REPORTED = ("cap_shallow", "cap_deep", "cover", "efficiency", "zero_cycles", "deployed_reach", "late_reach", "macros")
mean = dr.mean


def window(arms: dict, first: int, last: int) -> dict:
    return {a: {s: m for s, m in rows.items() if first <= s <= last} for a, rows in arms.items()}


def _paired(arms: dict, key: str) -> list[tuple[int, float, float]]:
    xs, ys = arms.get(ARM, {}), arms.get(REFERENCE, {})
    out = []
    for s in sorted(set(xs) & set(ys)):
        x, y = dr.derived(xs[s]).get(key), dr.derived(ys[s]).get(key)
        if x is not None and y is not None:
            out.append((s, x, y))
    return out


def confirm(arms: dict) -> dict:
    """arms: diagnose_report.load output already cut to the window. Returns the measures and the four verdicts."""
    diff = {k: dr.pair(arms, ARM, REFERENCE, k) for k in ("cap", "cap_big", "cap_gain", "evals_total") + REPORTED}
    ev = _paired(arms, "evals_total")
    own = [x for _, x, _ in _paired(arms, "cap_gain")]
    own_ci = bootstrap_ci(own) if len(own) > 1 else (float("nan"),) * 2
    res = {"seeds": [s for s, _, _ in ev], "diff": diff,
           "evals": {"arm": mean([x for _, x, _ in ev]), "reference": mean([y for _, _, y in ev])} if ev else None,
           "own_gain": {"mean": mean(own), "ci": list(own_ci), "n": len(own)} if own else None}
    c1 = diff["cap"]
    verdicts = {}
    if c1:
        verdicts["C1: cond-topk - reference deployed pass >= +0.05 with the CI excluding 0"] = \
            bool(c1["mean"] >= LIFT and c1["ci"][0] > 0)
    if ev:
        ratio = res["evals"]["arm"] / res["evals"]["reference"]
        res["evals"]["ratio"] = ratio
        verdicts["C2: at least 10% fewer evaluations"] = bool(ratio <= 1 - SAVING)
    if own and diff["cap_gain"]:
        verdicts["C3: no compounding (own cycle-20 -> last change and its difference from the reference both <= +0.05)"] = \
            bool(res["own_gain"]["mean"] <= CREEP and diff["cap_gain"]["mean"] <= CREEP)
    if c1 and diff["cap_big"]:
        verdicts["C4: the lift at 4x budget is smaller than at the fixed budget"] = bool(diff["cap_big"]["mean"] < c1["mean"])
    res["verdicts"] = verdicts
    return res


def _fmt(r: dict | None, scale: float = 1.0, nd: int = 3) -> str:
    if r is None:
        return "n/a"
    return (f"{r['mean'] / scale:+.{nd}f} [{r['ci'][0] / scale:+.{nd}f}, {r['ci'][1] / scale:+.{nd}f}]"
            f" p={r['p']:.3f} {r['wins']}/{r['losses']} (n={r['n']})")


def report(res: dict, first: int, last: int) -> list[str]:
    d = res["diff"]
    out = [f"# Confirmation of the cond-topk lift (seeds {first}-{last}; cond-topk minus reference, paired by seed)", ""]
    if len(res["seeds"]) < 40:
        out += [f"WARNING: {len(res['seeds'])} paired seeds, 40 were pre-registered.", ""]
    out += ["## Verdicts (pre-registered)", ""]
    out += [f"- {'HOLDS' if v else 'FAILS'}  {k}" for k, v in res["verdicts"].items()] or ["- (no paired seeds)"]
    out += ["", "## Measures", "",
            f"- deployed pass at the last cycle (cap): {_fmt(d['cap'])}",
            f"- the same at 4x the search budget (cap_big): {_fmt(d['cap_big'])}",
            f"- own change of deployed pass from cycle 20: {res['own_gain']['mean']:+.3f} "
            f"[{res['own_gain']['ci'][0]:+.3f}, {res['own_gain']['ci'][1]:+.3f}]" if res["own_gain"] else "- own change: n/a",
            f"- its difference from the reference's change: {_fmt(d['cap_gain'])}",
            f"- evaluations, in thousands: {_fmt(d['evals_total'], 1000, 0)}; cond-topk "
            f"{res['evals']['arm'] / 1000:.0f}k against {res['evals']['reference'] / 1000:.0f}k, "
            f"ratio {res['evals']['ratio']:.2f}" if res["evals"] else "- evaluations: n/a",
            "", "## Reported, gating nothing", ""]
    out += [f"- {k}: {_fmt(d[k])}" for k in REPORTED]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--seeds", type=int, nargs=2, default=(60, 99), metavar=("FIRST", "LAST"))
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    arms = window(dr.load(a.folder), *a.seeds)
    res = confirm(arms)
    lines = report(res, *a.seeds)
    print("\n".join(lines))
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "confirm.json").write_text(json.dumps(res, indent=1, default=float))
        (a.out / "confirm.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
