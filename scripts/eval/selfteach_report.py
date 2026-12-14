"""The pooled verdict of the generalisation study (14 Dec): several seeds of scripts/run/run_selfteach.py, each judged
on tasks chosen by coverage (`--uncovered`), read together.

    python scripts/eval/selfteach_report.py runs/selfteach5-s0-*/results/selfteach/qwen3-4b-g5-s0 \\
        runs/selfteach5-s1-*/results/selfteach/qwen3-4b-g5-s1 runs/selfteach5-s2-*/results/selfteach/qwen3-4b-g5-s2 \\
        --out /tmp/selfteach5

Pre-registered (written 14 Dec, before any selfteach5 job ran; research/LEADS.md, "The generalisation study"):

On the UNCOVERED judge tasks (no program of any corpus, the students' or the frozen control's, computes them),
pooled over seeds, the last generation (L) against
  H1 growth       the first generation (g1)
  H2 compounding  the frozen control (the same generations of experience from the search alone)
  H3 beyond DSL   the random-program control (dreams: as many programs of the same lengths)
Exact two-sided sign test on the tasks exactly one of the two solves; Holm across H1-H3. A hypothesis is
SIGNIFICANT if its Holm p < 0.05 and L wins more of those tasks than it loses. The HEADLINE ("the student
generalises beyond what it was taught, and its own generations make it better at that than the search's
experience or the DSL alone") needs H1, H2 and H3 all significant, and L's uncovered rate above the comparison's in
at least 2 of the 3 seeds for each. A seed with no judge is MISSING, and a missing seed fails the headline.
Reported, not decided on: the same tests on covered tasks and overall; g1 against the base on uncovered tasks;
per generation, the verified solves the student wrote inside the loop against the search alone on the same world.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from medha.stats import holm  # noqa: E402
from medha.stats import sign_test  # noqa: E402

HYPOTHESES = {"H1 growth": "g1", "H2 compounding": "frozen", "H3 beyond DSL": "dreams"}


def load(folder: Path) -> dict | None:
    j = folder / "judge" / "judge.json"
    if not j.exists():
        return None
    judged = json.loads(j.read_text())
    if judged.get("covered") is None:
        raise SystemExit(f"{j} has no coverage flags: not a run judged with --corpus")
    summary = json.loads((folder / "summary.json").read_text()) if (folder / "summary.json").exists() else {}
    gens = sorted((n for n in judged["scores"] if n.startswith("g") and n[1:].isdigit()), key=lambda n: int(n[1:]))
    return {"folder": str(folder), "scores": judged["scores"], "covered": judged["covered"], "gens": gens,
            "summary": summary}


def subset(solved: list, flags: list, want_covered: bool | None) -> list:
    return [s for s, f in zip(solved, flags) if want_covered is None or f == want_covered]


def rate(xs: list) -> float | None:
    return sum(xs) / len(xs) if xs else None


def pooled(runs: list[dict], a_of, b: str, want_covered: bool | None) -> dict:
    """a (a function of the run: its last generation, say) vs b, every seed's tasks of one kind concatenated."""
    xa, xb = [], []
    for r in runs:
        a = a_of(r)
        if a not in r["scores"] or b not in r["scores"]:
            continue
        xa += subset(r["scores"][a]["solved"], r["covered"], want_covered)
        xb += subset(r["scores"][b]["solved"], r["covered"], want_covered)
    return {**sign_test(xa, xb), "n": len(xa), "rate_a": rate(xa), "rate_b": rate(xb)}


def per_seed_ahead(runs: list[dict], b: str) -> list[bool | None]:
    """Whether the last generation's uncovered rate is above b's, seed by seed (None: b or the tasks missing)."""
    out = []
    for r in runs:
        last = r["gens"][-1] if r["gens"] else None
        if last is None or b not in r["scores"] or all(r["covered"]):
            out.append(None)
            continue
        ra = rate(subset(r["scores"][last]["solved"], r["covered"], False))
        rb = rate(subset(r["scores"][b]["solved"], r["covered"], False))
        out.append(ra > rb)
    return out


def report(folders: list[Path], seeds_expected: int = 3) -> tuple[dict, list[str]]:
    loaded = [(f, load(f)) for f in folders]
    runs = [r for _, r in loaded if r is not None]
    missing = [str(f) for f, r in loaded if r is None]
    last = lambda r: r["gens"][-1]
    tests = {h: pooled(runs, last, b, False) for h, b in HYPOTHESES.items()} if runs else {}
    adj = holm({h: t["p"] for h, t in tests.items()}) if tests else {}
    ahead = {h: per_seed_ahead(runs, b) for h, b in HYPOTHESES.items()}
    sig = {h: adj.get(h, 1.0) < 0.05 and tests[h]["wins"] > tests[h]["losses"] for h in tests}
    consistent = {h: sum(x is True for x in ahead[h]) >= 2 for h in HYPOTHESES}
    complete = len(runs) >= seeds_expected and not missing
    headline = complete and all(sig.get(h, False) and consistent[h] for h in HYPOTHESES)
    secondary = {
        "g1 - base, uncovered": pooled(runs, lambda r: "g1", "base", False),
        **{f"L - {b}, covered": pooled(runs, last, b, True) for b in HYPOTHESES.values()},
        **{f"L - {b}, all tasks": pooled(runs, last, b, None) for b in HYPOTHESES.values()},
    } if runs else {}
    in_loop = [{"folder": r["folder"], "generations": [{"generation": g["generation"], **g.get("in_loop", {})}
                                                       for g in r["summary"].get("generations", [])
                                                       if g.get("in_loop")]} for r in runs]
    out = {"seeds_judged": len(runs), "missing": missing, "tests": tests, "holm": adj, "significant": sig,
           "per_seed_ahead": ahead, "consistent": consistent, "headline": headline, "secondary": secondary,
           "in_loop": in_loop}

    lines = ["# The generalisation study: does the student solve what it was never taught, and get better at it?", "",
             f"Seeds judged: {len(runs)} of {seeds_expected}" + (f"; MISSING: {', '.join(missing)}" if missing else ""),
             "", "Uncovered judge tasks (no corpus program computes them), pooled over seeds, last generation (L):", "",
             "| hypothesis | L vs | wins / losses | rate L / other | p | p (Holm) | seeds where L is ahead | verdict |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for h, b in HYPOTHESES.items():
        if h not in tests:
            continue
        t = tests[h]
        fmt = lambda x: "-" if x is None else f"{x:.3f}"
        seeds = " ".join({True: "yes", False: "no", None: "-"}[x] for x in ahead[h])
        lines.append(f"| {h} | {b} | {t['wins']} / {t['losses']} | {fmt(t['rate_a'])} / {fmt(t['rate_b'])} | "
                     f"{t['p']:.4f} | {adj[h]:.4f} | {seeds} | {'SIGNIFICANT' if sig[h] else 'not significant'} |")
    lines += ["", f"**Headline: {'MADE' if headline else 'NOT MADE'}**" +
              ("" if complete else " (a seed is missing: the rule fails a missing seed)"), "",
              "Reported, not decided on:", "", "| comparison | wins / losses | rate a / b | p |", "| --- | --- | --- | --- |"]
    for k, t in secondary.items():
        if t["n"]:
            lines.append(f"| {k} | {t['wins']} / {t['losses']} | {t['rate_a']:.3f} / {t['rate_b']:.3f} | {t['p']:.4f} |")
    for r in in_loop:
        if r["generations"]:
            lines += ["", f"In-loop solves ({r['folder']}): " + "; ".join(
                f"g{g['generation']}: student run {g['student_run']['llm']} written by the model / "
                f"{g['student_run']['symbolic']} by the search, search alone {g['frozen_run']['symbolic']}"
                for g in r["generations"])]
    return out, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+", type=Path, help="each seed's selfteach output folder")
    ap.add_argument("--seeds", type=int, default=3, help="seeds the study registered")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out, lines = report(a.folders, a.seeds)
    dest = Path(a.out)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "verdicts.json").write_text(json.dumps(out, indent=1, default=str))
    (dest / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
