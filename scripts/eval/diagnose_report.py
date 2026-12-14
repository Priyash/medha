"""The diagnosis tables from scripts/run/diagnose_leads.py output (exploratory: no verdicts, no correction).

    python scripts/eval/diagnose_report.py results/diagnose --out results/diagnose/report [--stored results/leads]

Per arm, means over seeds of:
  the wall      peak reach, the cycle it is reached, whether reach later breaks (falls 2 or more below its running
                maximum) and the first cycle it does, the drop from peak to the end, how many cycles the system
                solved at most 1 of its 24 training tasks (nothing certified, so nothing to learn from), and
                whether it ends in that state
  capability    the DEPLOYED system at the last snapshot, a fixed search budget, tasks of the world as it then is:
                pass rate overall / shallow (depth <= 8) / deep (>= 10), the deployed reach (deepest tested depth
                with every shallower tested depth at >= 0.6; coarse: depths 2, 4, ..., 16, 20) against the
                training-time reach of the same cycle
  cover         the share of those tasks the library writes in at most the search's 4 symbols, and the search's
                efficiency (pass rate among those); cap_big: pass at 4x the budget
  retention     the last system on the world of an earlier snapshot, minus the system of that snapshot on it:
                negative is forgetting
  phases        exact evaluations while learning (wake) and evaluating
  policy        mass on macros
Then paired comparisons by seed: mean difference, bootstrap 95% CI, sign-flip p, wins/losses. They are for finding
what limits each idea. A claim that an idea works or fails still needs its own pre-registered confirmation on fresh
seeds. `--stored` checks that the instrumented runs reproduce the earlier study's reach series exactly.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from medha.stats import bootstrap_ci, sign_flip_p  # noqa: E402

COVER_SYMBOLS = 4        # the search's depth: a task needing more symbols cannot be found at any budget
GOOD = 0.6               # the loop's own bar for "mastered a depth"
mean = lambda xs: sum(xs) / len(xs) if xs else None  # noqa: E731


def load(folder: Path) -> dict[str, dict[int, dict]]:
    arms: dict[str, dict[int, dict]] = {}
    for f in folder.glob("*/s*.json"):
        m = json.loads(f.read_text())
        if "diag" in m:
            arms.setdefault(m["arm"], {})[m["seed"]] = m
    return arms


def deployed_reach(row: dict) -> int:
    """Deepest tested depth such that every tested depth up to it has pass rate >= GOOD (0 if the first fails)."""
    by: dict[int, list] = {}
    for d, p in zip(row["depth"], row["pass"]):
        by.setdefault(d, []).append(p)
    best = 0
    for d in sorted(by):
        if mean(by[d]) < GOOD:
            break
        best = d
    return best


def first_break(reach: list) -> int | None:
    top = 0
    for i, r in enumerate(reach):
        if top - r >= 2:
            return i + 1
        top = max(top, r)
    return None


def derived(m: dict) -> dict:
    d = m["diag"]
    reach, series = m["reach"], d["series"]
    out = {"late_reach": m["late_reach"], "late_sealed": m["late_sealed"], "peak": max(reach),
           "peak_cycle": reach.index(max(reach)) + 1, "drop": max(reach) - reach[-1],
           "evals_wake": d["phase_evals"]["wake"], "evals_eval": d["phase_evals"]["eval"],
           "evals_total": d["total_evals"]}
    brk = first_break(reach)
    out["broke"], out["break_cycle"] = int(brk is not None), brk
    solved = [x["train_solved"] for x in series]
    out["zero_cycles"] = sum(s <= 1 for s in solved)
    out["terminal"] = int(len(solved) >= 5 and all(s <= 1 for s in solved[-5:]))
    out["solved_late"] = mean(solved[-10:])
    out["admitted"] = sum(x["admitted"] for x in series)
    out["admitted_late"] = sum(x["admitted"] for x in series[20:])
    out["library_final"] = series[-1]["library"] if series else None
    snaps = d["snaps"]
    rows = {(r["t"], r["age"]): r for r in d["capability"]}
    every = sorted(set(snaps) | set(d.get("dsnaps", [])))
    if snaps and (max(snaps), max(snaps)) in rows:
        last = max(snaps)
        r = rows[(last, last)]
        P, D, C = r["pass"], r["depth"], r["cover"]
        covered = [c <= COVER_SYMBOLS for c in C]
        out["cap"] = mean(P)
        out["cap_shallow"] = mean([p for p, x in zip(P, D) if x <= 8])
        out["cap_deep"] = mean([p for p, x in zip(P, D) if x >= 10])
        out["cover"] = mean([int(c) for c in covered])
        out["cover_deep"] = mean([int(c) for c, x in zip(covered, D) if x >= 10])
        out["efficiency"] = mean([p for p, c in zip(P, covered) if c])
        out["deployed_reach"] = deployed_reach(r)
        out["train_reach"] = reach[last - 1]
        out["reach_gap"] = reach[last - 1] - out["deployed_reach"]
        if "pass_big" in r:
            out["cap_big"] = mean(r["pass_big"])
            out["efficiency_big"] = mean([p for p, c in zip(r["pass_big"], covered) if c])
        if (20, 20) in rows and last > 20:        # compounding: does the deployed pass rate still rise after cycle 20?
            out["cap_gain"] = out["cap"] - mean(rows[(20, 20)]["pass"])
            out["cover_gain"] = out["cover"] - mean([int(c <= COVER_SYMBOLS) for c in rows[(20, 20)]["cover"]])
            out["cap_deep_gain"] = out["cap_deep"] - mean([p for p, x in zip(rows[(20, 20)]["pass"], rows[(20, 20)]["depth"])
                                                           if x >= 10])
        for age in snaps[:-1]:
            now, then = rows.get((last, age)), rows.get((age, age))
            if now and then:
                out[f"retention_{age}"] = mean(now["pass"]) - mean(then["pass"])
        for t in every:
            if (t, t) in rows:
                out[f"cap_t{t}"] = mean(rows[(t, t)]["pass"])
                out[f"cap_shallow_t{t}"] = mean([p for p, x in zip(rows[(t, t)]["pass"], rows[(t, t)]["depth"]) if x <= 8])
                out[f"cap_deep_t{t}"] = mean([p for p, x in zip(rows[(t, t)]["pass"], rows[(t, t)]["depth"]) if x >= 10])
                out[f"cover_t{t}"] = mean([int(c <= COVER_SYMBOLS) for c in rows[(t, t)]["cover"]])
                out[f"deployed_reach_t{t}"] = deployed_reach(rows[(t, t)])
                out[f"train_reach_t{t}"] = reach[t - 1]
    for t in range(5, len(series) + 1, 5):      # 5-cycle means ending at t: the study's own held-out and training signals
        out[f"sealed_t{t}"] = mean([x["sealed"] for x in series[t - 5:t]])
        out[f"solved_t{t}"] = mean([x["train_solved"] for x in series[t - 5:t]])
        out[f"library_t{t}"] = series[t - 1]["library"]
    for ps in d.get("policy_series", []):
        out[f"macro_mass_t{ps['c']}"] = ps.get("macro_mass_at_start")
        out[f"macro_share_all_t{ps['c']}"] = ps.get("macro_token_share_all")
    lens = [v["len"] for v in d["macros"].values()]
    out["macros"] = len(lens)
    out["macro_len"] = mean(lens)
    out.update({k: v for k, v in d["policy"].items() if k.startswith("macro_")})
    return out


def pair(arms, a: str, b: str, key: str) -> dict | None:
    xs, ys = arms.get(a, {}), arms.get(b, {})
    d = []
    for s in sorted(set(xs) & set(ys)):
        x, y = derived(xs[s]).get(key), derived(ys[s]).get(key)
        if x is not None and y is not None:
            d.append(x - y)
    if len(d) < 2:
        return None
    lo, hi = bootstrap_ci(d)
    return {"n": len(d), "mean": sum(d) / len(d), "ci": [lo, hi], "p": sign_flip_p(d),
            "wins": sum(x > 0 for x in d), "losses": sum(x < 0 for x in d)}


def corr(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sx = sum((x - mx) ** 2 for x in xs) ** 0.5
    sy = sum((y - my) ** 2 for y in ys) ** 0.5
    return None if sx == 0 or sy == 0 else sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


ASSOCIATIONS = (    # across the reference's seeds (associations, not causes: the control arms are the causal tests)
    ("macro_mass_t40", "cap_shallow_t40", "the more of the policy's start mass is on macros, the fewer shallow tasks pass?"),
    ("macro_mass_t40", "late_sealed", "... and the fewer held-out depth 2-5 tasks pass?"),
    ("cover_t40", "cap_deep_t40", "the more tasks the library writes in <= 4 symbols, the more deep tasks pass?"),
    ("cover_t40", "cap_t40", "... and the more tasks pass overall?"),
    ("library_t40", "cover_t40", "the bigger the library, the more it covers?"),
    ("admitted_late", "late_reach", "macros admitted after cycle 20 vs late reach"),
    ("zero_cycles", "late_reach", "cycles with nothing certified vs late reach"),
    ("peak", "drop", "the higher the peak, the bigger the fall?"))


def reproduction(arms, stored: Path) -> dict[str, tuple[int, int]]:
    """Per arm: (runs whose reach series equals the earlier study's for the same seed, runs compared)."""
    out = {}
    for a, seeds in arms.items():
        same = total = 0
        for s, m in seeds.items():
            f = stored / a / f"s{s}.json"
            if f.exists():
                total += 1
                same += json.loads(f.read_text())["reach"] == m["reach"]
        if total:
            out[a] = (same, total)
    return out


ARM_ORDER = ("reference", "no-knowledge", "no-policy", "no-amplification", "amp-matched-budget", "amp-2x-budget",
             "recency", "recency-100", "recency-300", "macro-24", "mine-32", "world-slow", "fresh", "decay-100", "decay-350",
             "conditioned", "topk", "cond-topk", "cond-topk-deep", "mdl", "cond-topk-mdl", "hier", "cond-topk-hier", "none")
COMPARISONS = {   # name: (arm, minus arm)
    "knowledge": ("reference", "no-knowledge"), "policy": ("reference", "no-policy"),
    "amplification": ("reference", "no-amplification"),
    "amplification vs matched compute": ("reference", "amp-matched-budget"),
    "recency (30) vs all history": ("recency", "reference"),
    "recency 100 vs all history": ("recency-100", "reference"),
    "recency 300 vs all history": ("recency-300", "reference"),
    "recency 100 vs 30": ("recency-100", "recency"),
    "recency 300 vs 30": ("recency-300", "recency"),
    "a fresher curriculum": ("fresh", "reference"),
    "smooth recency, half-life ~100 programs": ("decay-100", "reference"),
    "smooth recency, half-life ~350 programs": ("decay-350", "reference"),
    "macros up to 24 steps": ("macro-24", "reference"),
    "32 candidates a cycle": ("mine-32", "reference"),
    "a slower world (1 routine a cycle)": ("world-slow", "reference"),
    "a search that reads the task (conditioned - reference)": ("conditioned", "reference"),
    "... and tries only its best symbols (cond-topk - reference)": ("cond-topk", "reference"),
    "pruning, given that it reads the task (cond-topk - conditioned)": ("cond-topk", "conditioned"),
    "macros of macros (hier - reference)": ("hier", "reference"),
    "macros of macros under pruning (cond-topk-hier - cond-topk)": ("cond-topk-hier", "cond-topk"),
    "both together (cond-topk-hier - reference)": ("cond-topk-hier", "reference"),
    "blind pruning (topk - reference)": ("topk", "reference"),
    "a deeper search under pruning (cond-topk-deep - cond-topk)": ("cond-topk-deep", "cond-topk"),
    "MDL admission (mdl - reference)": ("mdl", "reference"),
    "MDL admission under pruning (cond-topk-mdl - cond-topk)": ("cond-topk-mdl", "cond-topk")}
PAIR_METRICS = ("late_reach", "peak", "drop", "zero_cycles", "cap", "cap_shallow", "cap_deep", "cover",
                "efficiency", "cap_big", "retention_20", "admitted_late", "cap_gain", "cover_gain", "cap_deep_gain",
                "evals_total")
WALL_COLS = ("late_reach", "peak", "peak_cycle", "broke", "break_cycle", "drop", "zero_cycles", "terminal",
             "solved_late", "admitted", "admitted_late", "library_final")
CAP_COLS = ("late_sealed", "cap", "cap_shallow", "cap_deep", "train_reach", "deployed_reach", "reach_gap", "cover",
            "efficiency", "cap_big", "retention_20", "evals_wake", "evals_eval", "macros", "macro_len",
            "macro_mass_at_start", "macro_token_share_fit")


def fmt(x, nd=2):
    return "" if x is None else (f"{x:,.0f}" if abs(x) >= 1000 else f"{x:.{nd}f}")


def means(arms, order, cols):
    return {a: {c: mean([v for v in (derived(m).get(c) for m in arms[a].values()) if v is not None]) for c in cols}
            for a in order}


def table(title: str, order, arms, cols, data) -> list[str]:
    return [title, "", "| arm | n | " + " | ".join(cols) + " |", "| --- | --- | " + " | ".join("---" for _ in cols) + " |"
            ] + [f"| {a} | {len(arms[a])} | " + " | ".join(fmt(data[a][c]) for c in cols) + " |" for a in order] + [""]


def report(arms, stored: Path | None = None) -> tuple[list[str], dict]:
    order = [a for a in ARM_ORDER if a in arms] + [a for a in sorted(arms) if a not in ARM_ORDER]
    wall, cap = means(arms, order, WALL_COLS), means(arms, order, CAP_COLS)
    lines = ["# What limits each lead (exploratory; paired by seed)", ""]
    if stored is not None and stored.exists():
        rep = reproduction(arms, stored)
        bad = {a: v for a, v in rep.items() if v[0] != v[1]}
        lines += ["Instrumenting changes nothing: the reach series equals the earlier study's for the same seed in "
                  + ", ".join(f"{a} {s}/{n}" for a, (s, n) in rep.items()) + ("." if not bad else
                  f". NOT IDENTICAL for {', '.join(bad)}: do not trust the comparison with the earlier study."), ""]
    lines += table("## The wall: how far reach climbs, when it breaks, and whether the system is left with nothing to "
                   "learn from (zero_cycles: cycles solving at most 1 of 24 training tasks; terminal: the last 5 "
                   "were all like that; admitted: macros admitted in the whole run / after cycle 20)", order, arms,
                   WALL_COLS, wall)
    lines += table("## Deployed capability at the last snapshot (fixed budget; the world as it then is). cover: share "
                   "of tasks the library writes in <= 4 symbols; efficiency: pass among those; cap_big: pass at 4x the "
                   "budget; retention_20: the last system on the world of cycle 20 minus the cycle-20 system on it; "
                   "reach_gap: training reach minus deployed reach", order, arms, CAP_COLS, cap)
    pairs = {}
    lines += ["## Paired by seed (first arm minus second)", "",
              "| comparison | metric | n | mean difference | 95% CI | p (sign-flip) | wins/losses |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for name, (a, b) in COMPARISONS.items():
        for k in PAIR_METRICS:
            r = pair(arms, a, b, k)
            pairs[f"{name}|{k}"] = r
            if r:
                lines.append(f"| {name} ({a} - {b}) | {k} | {r['n']} | {r['mean']:+.3f} | "
                             f"[{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] | {r['p']:.4f} | {r['wins']}/{r['losses']} |")
    ref = arms.get("reference", {})
    snaps = sorted({t for m in ref.values() for t in m["diag"]["snaps"]})
    every = sorted({t for m in ref.values() for t in set(m["diag"]["snaps"]) | set(m["diag"].get("dsnaps", []))})
    if ref and snaps:
        over = {}
        lines += ["", "## Over time, on the world as it is at each snapshot: training reach, deployed reach, deployed "
                      "pass rate (all, shallow, deep), library cover, and the policy's mass on macros", ""]
        for a in [a for a in ("reference", "recency", "fresh", "world-slow", "decay-100") if a in arms]:
            lines += [f"**{a}**", "", "| cycle | " + " | ".join(str(t) for t in every) + " |",
                      "| --- | " + " | ".join("---" for _ in every) + " |"]
            for key in ("train_reach", "deployed_reach", "cap", "cap_shallow", "cap_deep", "cover", "macro_mass",
                        "macro_share_all", "sealed", "solved", "library"):
                vals = [mean([v for v in (derived(m).get(f"{key}_t{t}") for m in arms[a].values()) if v is not None])
                        for t in every]
                over[f"{a}|{key}"] = vals
                lines.append(f"| {key} | " + " | ".join(fmt(v) for v in vals) + " |")
            lines.append("")
        rows = {}
        for m in ref.values():
            for r in m["diag"]["capability"]:
                rows.setdefault((r["t"], r["age"]), []).append(mean(r["pass"]))
        lines += ["", "The reference's pass rate (rows: the system at cycle t; columns: the world of cycle a):", "",
                  "| t \\ a | " + " | ".join(str(a) for a in snaps) + " |", "| --- | " + " | ".join("---" for _ in snaps) + " |"]
        for t in snaps:
            lines.append(f"| {t} | " + " | ".join(fmt(mean(rows[(t, a)])) if (t, a) in rows else "" for a in snaps) + " |")
        pairs["reference_over_time"] = over
        for t in (snaps[1], snaps[-1]) if len(snaps) > 1 else snaps:
            by: dict = {}
            for m in ref.values():
                r = next((r for r in m["diag"]["capability"] if r["t"] == t and r["age"] == t), None)
                for dep, p, c in zip(r["depth"], r["pass"], r["cover"]) if r else ():
                    by.setdefault(dep, []).append((p, c))
            lines += ["", f"The reference's system of cycle {t} on its own world, by task depth: pass rate / share "
                          "written in <= 4 symbols / mean fewest symbols that write the task:", "",
                      "| depth | " + " | ".join(str(d) for d in sorted(by)) + " |",
                      "| --- | " + " | ".join("---" for _ in by) + " |",
                      "| pass | " + " | ".join(fmt(mean([p for p, _ in by[d]])) for d in sorted(by)) + " |",
                      "| covered | " + " | ".join(fmt(mean([int(c <= COVER_SYMBOLS) for _, c in by[d]])) for d in sorted(by)) + " |",
                      "| symbols | " + " | ".join(fmt(mean([c for _, c in by[d]]), 1) for d in sorted(by)) + " |"]
    if ref:
        lines += ["", "## Across the reference's seeds (associations, not causes)", "",
                  "| x | y | n | r | question |", "| --- | --- | --- | --- | --- |"]
        assoc = {}
        for kx, ky, q in ASSOCIATIONS:
            pts = [(derived(m).get(kx), derived(m).get(ky)) for m in ref.values()]
            pts = [(x, y) for x, y in pts if x is not None and y is not None]
            r = corr([x for x, _ in pts], [y for _, y in pts])
            assoc[f"{kx}|{ky}"] = r
            lines.append(f"| {kx} | {ky} | {len(pts)} | {fmt(r)} | {q} |")
        pairs["associations"] = assoc
    return lines, {"wall": wall, "capability": cap, "pairs": pairs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stored", help="the earlier study's results/leads, to check the reach series reproduce")
    a = ap.parse_args()
    arms = load(Path(a.folder))
    lines, data = report(arms, Path(a.stored) if a.stored else None)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "diagnosis.json").write_text(json.dumps(data, indent=1))
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
