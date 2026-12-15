"""Zero-GPU analyses A1-A4 of a self-play run's logs (research/debate/plan.md section 1, with the judge's amendments in
research/debate/verdict.md). One run folder, one arm and one seed.

    python scripts/analysis/selfplay_logs.py <run folder> --out <dir> [--versus <other arm's run folder>] \\
        [--rejudge <dir>/verdicts.json]

The folder holds rollouts.jsonl and proposals.jsonl (medha/compounding/selfplay.py, the `_append` calls). Rows of the first
are one GRPO group each (u = update, round, kind world | proposed-first | proposed | proposer, task, depth, rewards,
answers) and one step row per update ({u, step: {entropy, nonfinite, groups, skipped, ...}}); rows of the second are one
proposal each ({round, valid, new, learnable, fp, rate}). Logged rounds are 0-based; the plan's "rounds 6-10" are 1-based
(ROUND_BASE), so a run of 10 rounds has rounds 1-10 here. `proposer` groups (the proposer's own training) are left out.

  A1 flat share       a group is flat iff max(rewards) - min < 1e-9 (no advantage, no gradient). Per round and kind: flat share,
                      split all-zero / all-one / partial; "identical" = flat with equal answers. Theil-Sen slope over rounds with a
                      bootstrap over updates. Flat share >= 0.70 in rounds 6-10 prints the verdict `starved`; identical answers
                      >= 0.5 of the all-one flats is collapse; informative groups per update against --versus below 1.25 is "H2
                      null expected by mechanism"; entropy (first 5 vs last 5 step rows), non-finite and skipped counts.
  A2 failed-token tail  DESCRIPTIVE ONLY, gates nothing (the judge: it does not predict E3). Where in a failed answer it first
                      departs from the best answer of its group, weighted by |advantage|; against a uniform-position control.
  A3 proposals        valid share, duplicates, learnable-new count and cumulative distinct fingerprints per round; supply bounded
                      if dup >= 0.6, or learnable-new < 3 in >= 5 rounds, or fingerprint increments in rounds 6-10 < half of 1-5;
                      proposer bottleneck if valid share < 0.3.
  A4 reward vs held-out first-visit world reward by round against the reward on revisits ("recall": first-visit slope <= 0 while
                      revisit reward rises); with --rejudge, "no transfer" (reward up, the per-sample list_functions CI holds 0)
                      and the realised discordance and win share against the design's 0.10 / 0.70.

Writes <out>/selfplay_logs.json and <out>/report.md. Pure Python, deterministic (seeded bootstrap).
"""

from __future__ import annotations

import argparse
import difflib
import itertools
import json
import random
import statistics
import sys
from pathlib import Path

ROUND_BASE = 1             # logged rounds are 0-based; the plan counts from 1
EPS = 1e-9
LATE = range(6, 11)        # rounds 6-10
EARLY = range(1, 6)        # rounds 1-5
FLAT_STARVED = 0.70
IDENTICAL_COLLAPSE = 0.5
INFORMATIVE_RATIO = 1.25
DESIGN_DISCORDANCE, DESIGN_WIN_SHARE = 0.10, 0.70


# ------------------------------------------------------------------ reading
def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError:               # a line cut off by a crash: the rest is still good
                continue
    return rows


def load(folder: str | Path) -> dict:
    folder = Path(folder)
    rows = read_jsonl(folder / "rollouts.jsonl")
    groups = [dict(r, rnd=int(r["round"]) + ROUND_BASE) for r in rows if "rewards" in r and r.get("kind") != "proposer"]
    steps = sorted((r for r in rows if "step" in r), key=lambda r: r.get("u", 0))
    props = [dict(r, rnd=int(r["round"]) + ROUND_BASE) for r in read_jsonl(folder / "proposals.jsonl")]
    return {"groups": groups, "steps": steps, "proposals": props}


def is_flat(rewards: list[float]) -> bool:
    return max(rewards) - min(rewards) < EPS


def flat_kind(rewards: list[float]) -> str:
    if max(rewards) < EPS:
        return "all_zero"
    return "all_one" if min(rewards) > 1 - EPS else "partial"


def theil_sen(xs: list[float], ys: list[float]) -> float | None:
    s = [(y2 - y1) / (x2 - x1) for (x1, y1), (x2, y2) in itertools.combinations(zip(xs, ys), 2) if x2 != x1]
    return statistics.median(s) if s else None


# ------------------------------------------------------------------ A1
def a1(groups: list[dict], steps: list[dict], boot: int = 500, seed: int = 0) -> dict:
    by_round: dict[int, dict] = {}
    by_kind: dict[tuple, dict] = {}
    per_u: dict[int, dict[int, list[int]]] = {}
    updates = {g["u"] for g in groups}
    for g in groups:
        r, flat = g["rewards"], is_flat(g["rewards"])
        for key, store in ((g["rnd"], by_round), ((g["rnd"], g["kind"]), by_kind)):
            c = store.setdefault(key, {"groups": 0, "flat": 0, "all_zero": 0, "all_one": 0, "partial": 0, "identical_one": 0})
            c["groups"] += 1
            if flat:
                c["flat"] += 1
                k = flat_kind(r)
                c[k] += 1
                if k == "all_one" and len({str(a) for a in g["answers"]}) == 1:
                    c["identical_one"] += 1
        a = per_u.setdefault(g["u"], {}).setdefault(g["rnd"], [0, 0])
        a[0] += 1
        a[1] += int(flat)
    rounds = sorted(by_round)
    share = {r: by_round[r]["flat"] / by_round[r]["groups"] for r in rounds}
    late = [by_round[r] for r in rounds if r in LATE]
    n_late = sum(c["groups"] for c in late)
    f_late = sum(c["flat"] for c in late) / n_late if n_late else None
    ones = sum(c["all_one"] for c in by_round.values())
    ident = sum(c["identical_one"] for c in by_round.values())
    slope = theil_sen(rounds, [share[r] for r in rounds])
    rng, slopes = random.Random(seed), []
    keys = sorted(per_u)
    for _ in range(boot if len(keys) > 1 else 0):
        tot: dict[int, list[int]] = {}
        for k in (rng.choice(keys) for _ in keys):
            for r, (g, f) in per_u[k].items():
                t = tot.setdefault(r, [0, 0])
                t[0] += g
                t[1] += f
        xs = sorted(r for r, (g, _) in tot.items() if g)
        s = theil_sen(xs, [tot[r][1] / tot[r][0] for r in xs])
        if s is not None:
            slopes.append(s)
    slopes.sort()
    ci = [slopes[int(0.025 * len(slopes))], slopes[max(0, int(0.975 * len(slopes)) - 1)]] if slopes else None
    ent = [s["step"].get("entropy") for s in steps if s["step"].get("entropy") is not None]
    informative = sum(c["groups"] - c["flat"] for c in by_round.values())
    return {
        "rounds": {r: dict(by_round[r], flat_share=share[r]) for r in rounds},
        "by_kind": {f"{r}|{k}": dict(c, flat_share=c["flat"] / c["groups"]) for (r, k), c in sorted(by_kind.items())},
        "flat_share_late": f_late, "groups_late": n_late, "slope": slope, "slope_ci": ci,
        "identical_share_of_all_one": ident / ones if ones else None, "all_one_flats": ones,
        "informative_per_update": informative / len(updates) if updates else None, "updates": len(updates),
        "entropy_first5": statistics.fmean(ent[:5]) if ent else None,
        "entropy_last5": statistics.fmean(ent[-5:]) if ent else None,
        "nonfinite": sum(1 for s in steps if s["step"].get("nonfinite")),
        "skipped": sum(int(s["step"].get("skipped", 0)) for s in steps),
        "starved": f_late is not None and f_late >= FLAT_STARVED,
        "collapse": bool(ones) and ident / ones >= IDENTICAL_COLLAPSE,
    }


# ------------------------------------------------------------------ A2 (descriptive only)
def first_diff(best: list[str], toks: list[str]) -> int:
    """Index in `toks` of the first whitespace token that differs from `best` (len(toks) if it never does)."""
    for tag, _i1, _i2, j1, _j2 in difflib.SequenceMatcher(None, best, toks, autojunk=False).get_opcodes():
        if tag != "equal":
            return j1
    return len(toks)


def a2(groups: list[dict], seed: int = 0, draws: int = 200) -> dict:
    num = den = neg = tot = 0.0
    items: list[tuple[float, int]] = []
    n_groups = 0
    for g in groups:
        r, ans = g["rewards"], g["answers"]
        if is_flat(r):
            continue
        n_groups += 1
        m = sum(r) / len(r)
        adv = [x - m for x in r]
        bi = max(range(len(r)), key=lambda i: r[i])
        best = str(ans[bi]).split()
        for i, x in enumerate(r):
            toks = str(ans[i]).split()
            tot += abs(adv[i]) * len(toks)
            if adv[i] < 0:
                neg += abs(adv[i]) * len(toks)
            if x < r[bi] - EPS and toks:
                w, d = abs(adv[i]), first_diff(best, toks)
                num += w * (len(toks) - d)
                den += w * len(toks)
                items.append((w, len(toks)))
    tail = num / den if den else None
    rng = random.Random(seed)
    ctrl = None
    if den:
        vals = [sum(w * (L - rng.uniform(0, L)) for w, L in items) / den for _ in range(draws)]
        ctrl = statistics.fmean(vals)
    n_share = neg / tot if tot else None
    flags = None
    if tail is not None and n_share is not None and ctrl is not None:
        flags = {"tail>=0.40": tail >= 0.40, "N>=0.55": n_share >= 0.55, "tail-control>=0.05": tail - ctrl >= 0.05}
    return {"tail": tail, "negative_share": n_share, "control": ctrl, "groups": n_groups, "failed_answers": len(items),
            "descriptive_thresholds": flags}


# ------------------------------------------------------------------ A3
def a3(props: list[dict]) -> dict:
    by: dict[int, list[dict]] = {}
    for p in props:
        by.setdefault(p["rnd"], []).append(p)
    seen: set = set()
    rounds = {}
    for r in range(1, max(by, default=0) + 1):
        rows = by.get(r, [])
        valid = [p for p in rows if p.get("valid")]
        fps = {p["fp"] for p in valid if p.get("fp")}
        fresh = fps - seen
        seen |= fps
        rounds[r] = {"asked": len(rows), "valid": len(valid), "valid_share": len(valid) / len(rows) if rows else None,
                     "dup": sum(1 for p in valid if not p.get("new")),
                     "dup_share": sum(1 for p in valid if not p.get("new")) / len(valid) if valid else None,
                     "learnable_new": sum(1 for p in rows if p.get("learnable")), "fp_new": len(fresh),
                     "fp_cumulative": len(seen)}
    asked = sum(c["asked"] for c in rounds.values())
    valid = sum(c["valid"] for c in rounds.values())
    dup = sum(c["dup"] for c in rounds.values())
    dup_share = dup / valid if valid else None
    low = sum(1 for c in rounds.values() if c["learnable_new"] < 3)
    inc_early = sum(rounds[r]["fp_new"] for r in EARLY if r in rounds)
    inc_late = sum(rounds[r]["fp_new"] for r in LATE if r in rounds)
    have_late = any(r in rounds for r in LATE)
    conds = {"dup>=0.6": dup_share is not None and dup_share >= 0.6,
             "learnable-new<3 in >=5 rounds": low >= 5,
             "fp increments 6-10 < half of 1-5": bool(have_late and inc_early > 0 and inc_late < inc_early / 2)}
    return {"rounds": rounds, "valid_share": valid / asked if asked else None, "dup_share": dup_share,
            "rounds_below_3_learnable": low, "fp_increments_1_5": inc_early, "fp_increments_6_10": inc_late,
            "conditions": conds, "supply_bounded": any(conds.values()),
            "proposer_bottleneck": bool(asked) and valid / asked < 0.3}


# ------------------------------------------------------------------ A4
def a4(groups: list[dict], rejudge: dict | None = None) -> dict:
    seen: set = set()
    first: dict[int, list[float]] = {}
    again: dict[int, list[float]] = {}
    for g in sorted(groups, key=lambda g: g["u"]):
        reward = sum(g["rewards"]) / len(g["rewards"])
        if g["task"] in seen:
            again.setdefault(g["rnd"], []).append(reward)
        else:
            seen.add(g["task"])
            if g["kind"] == "world":
                first.setdefault(g["rnd"], []).append(reward)

    def curve(d):
        xs = sorted(d)
        ys = [statistics.fmean(d[x]) for x in xs]
        return xs, ys, (theil_sen(xs, ys) if len(xs) >= 3 else None)

    fx, fy, fs = curve(first)
    rx, ry, rs = curve(again)
    out = {"first_visit": dict(zip(fx, fy)), "first_visit_slope": fs, "revisit": dict(zip(rx, ry)), "revisit_slope": rs,
           "recall": fs is not None and rs is not None and fs <= 0 < rs, "no_transfer": None, "realised": {}}
    ext = ((rejudge or {}).get("parts", {}).get("external", {}).get("pass_rate", {}))
    for con, t in ext.items():
        out["realised"][con] = {"discordance": t.get("discordance"), "win_share": t.get("win_share"),
                                "design": [DESIGN_DISCORDANCE, DESIGN_WIN_SHARE], "ci": t.get("ci")}
    cis = [t["ci"] for t in ext.values() if t.get("ci")]
    if fs is not None and cis:
        out["no_transfer"] = bool(fs > 0 and any(lo <= 0 <= hi for lo, hi in cis))
    return out


# ------------------------------------------------------------------ report
def fmt(x, nd=3):
    return "n/a" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def report(res: dict) -> list[str]:
    A1, A2, A3, A4 = res["a1"], res["a2"], res["a3"], res["a4"]
    out = [f"# Self-play logs: {res['groups']} groups, {A1['updates']} updates", "", "## A1 flat share", "",
           "| round | groups | flat | all-zero | all-one | partial | identical (of all-one) | flat share |",
           "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r, c in A1["rounds"].items():
        out.append(f"| {r} | {c['groups']} | {c['flat']} | {c['all_zero']} | {c['all_one']} | {c['partial']} | "
                   f"{c['identical_one']} | {c['flat_share']:.2f} |")
    ci = A1["slope_ci"]
    out += ["", f"Flat share, rounds 6-10: {fmt(A1['flat_share_late'], 2)} over {A1['groups_late']} groups. Theil-Sen slope per "
            f"round {fmt(A1['slope'], 4)}" + (f" (95% bootstrap over updates [{ci[0]:.4f}, {ci[1]:.4f}])" if ci else "") + ".",
            f"Informative groups per update: {fmt(A1['informative_per_update'], 2)}. Entropy, first 5 vs last 5 updates: "
            f"{fmt(A1['entropy_first5'])} vs {fmt(A1['entropy_last5'])}. Non-finite steps {A1['nonfinite']}, skipped groups "
            f"{A1['skipped']}.", ""]
    if A1["flat_share_late"] is None:
        out.append("A1 verdict: insufficient data (no groups in rounds 6-10)")
    elif A1["starved"]:
        out.append(f"A1 verdict: starved (flat share {A1['flat_share_late']:.2f} >= 0.70 in rounds 6-10): the H2 and H4 nulls "
                   "are uninformative")
    else:
        out.append(f"A1 verdict: flat share {A1['flat_share_late']:.2f} is below 0.70 in rounds 6-10")
    if A1["collapse"]:
        out.append(f"A1 collapse: identical answers are {A1['identical_share_of_all_one']:.2f} >= 0.5 of the all-one flat groups")
    if res.get("versus") is not None:
        v = res["versus"]
        out.append(f"A1 informative groups per update, this arm / the other: {v['ratio']:.2f}" +
                   (" < 1.25: H2 null expected by mechanism" if v["mechanism_null"] else " (>= 1.25)"))
    out += ["", "## A2 failed-token tail (DESCRIPTIVE ONLY: gates nothing)", "",
            f"Tail {fmt(A2['tail'])}, negative-advantage share N {fmt(A2['negative_share'])}, uniform control "
            f"{fmt(A2['control'])}, over {A2['groups']} non-flat groups and {A2['failed_answers']} failed answers."]
    if A2["descriptive_thresholds"]:
        out.append("Thresholds of the plan, as description: " + ", ".join(
            f"{k} {'yes' if v else 'no'}" for k, v in A2["descriptive_thresholds"].items()))
    out += ["", "## A3 proposals", "", "| round | asked | valid | dup (of valid) | learnable-new | new fingerprints | cumulative |",
            "| --- | --- | --- | --- | --- | --- | --- |"]
    for r, c in A3["rounds"].items():
        out.append(f"| {r} | {c['asked']} | {c['valid']} | {c['dup']} | {c['learnable_new']} | {c['fp_new']} | {c['fp_cumulative']} |")
    on = [k for k, v in A3["conditions"].items() if v]
    out += ["", f"Valid share {fmt(A3['valid_share'], 2)}, dup share {fmt(A3['dup_share'], 2)}.",
            "A3 verdict: supply bounded (" + "; ".join(on) + ")" if A3["supply_bounded"] else "A3 verdict: supply not bounded"]
    if A3["proposer_bottleneck"]:
        out.append("A3: proposer is the bottleneck (valid share < 0.3)")
    out += ["", "## A4 reward vs held-out", "",
            f"First-visit world reward by round: {', '.join(f'{r}: {y:.3f}' for r, y in A4['first_visit'].items()) or 'none'}; "
            f"slope {fmt(A4['first_visit_slope'], 4)}.",
            f"Revisit reward by round: {', '.join(f'{r}: {y:.3f}' for r, y in A4['revisit'].items()) or 'none'}; "
            f"slope {fmt(A4['revisit_slope'], 4)}."]
    if A4["recall"]:
        out.append("A4: recall (first-visit reward flat or falling while the reward on revisits rises)")
    if A4["no_transfer"]:
        out.append("A4: no transfer (reward up, the per-sample list_functions interval holds 0)")
    for con, t in A4["realised"].items():
        out.append(f"A4 realised, {con}: discordance {fmt(t['discordance'], 3)} and win share {fmt(t['win_share'], 2)} against the "
                   f"design {t['design'][0]:.2f} / {t['design'][1]:.2f}")
    return out


def informative_per_update(folder: str | Path) -> float | None:
    d = load(folder)
    ups = {g["u"] for g in d["groups"]}
    return sum(1 for g in d["groups"] if not is_flat(g["rewards"])) / len(ups) if ups else None


def analyse(folder, versus=None, rejudge=None, boot: int = 500) -> dict:
    d = load(folder)
    res = {"groups": len(d["groups"]), "a1": a1(d["groups"], d["steps"], boot), "a2": a2(d["groups"]),
           "a3": a3(d["proposals"]), "a4": a4(d["groups"], rejudge), "versus": None}
    if versus:
        other, mine = informative_per_update(versus), res["a1"]["informative_per_update"]
        if other and mine is not None:
            ratio = mine / other
            res["versus"] = {"ratio": ratio, "mechanism_null": ratio < INFORMATIVE_RATIO}
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", help="a run folder with rollouts.jsonl and proposals.jsonl")
    ap.add_argument("--versus", default=None, help="the comparison arm's run folder (world, when this is anchored)")
    ap.add_argument("--rejudge", default=None, help="verdicts.json from scripts/eval/rejudge_persample.py compare")
    ap.add_argument("--bootstrap", type=int, default=500)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if not (Path(a.folder) / "rollouts.jsonl").exists():
        sys.exit(f"no rollouts.jsonl in {a.folder}")
    rejudge = json.loads(Path(a.rejudge).read_text()) if a.rejudge else None
    res = analyse(a.folder, a.versus, rejudge, a.bootstrap)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "selfplay_logs.json").write_text(json.dumps(res, indent=1, default=str))
    lines = report(res)
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
