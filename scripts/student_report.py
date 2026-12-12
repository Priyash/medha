"""Verdicts for the model-level studies, from the GPU runs' JSON: students compared task by task on the same tasks.

    python scripts/student_report.py leads runs/lead-students-<stamp>/results/compile --out /tmp/lead-students
    python scripts/student_report.py selfteach runs/selfteach-<stamp>/results/selfteach/qwen3-4b --out /tmp/selfteach

leads (pre-registered in medha/compute/plan.py, 12 Dec): one student per arm, each distilled from a no-LLM replay
with that lead switched, all judged no-library/no-search at depths 1-8 on the same tasks. For knowledge, policy
and amplification the reference student beats the ablated one task by task; for recency the recency student beats
the reference. Exact two-sided sign test on the tasks exactly one of the two solves; Holm across the four. A lead
is SIGNIFICANT if its Holm p < 0.05 and it wins more of those tasks than it loses.

selfteach (pre-registered in plan.py): growth = the last generation beats the first by >= 0.05 overall pass@k;
compounding = the last generation beats the frozen control by >= 0.05. PASS needs both. The task-by-task sign tests
are reported alongside; they are not part of the rule.
"""

from __future__ import annotations

import argparse
import json
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ablate_report import holm  # noqa: E402

LEADS = {   # lead: (student, minus student): predicted positive
    "knowledge": ("reference", "no-knowledge"),
    "policy": ("reference", "no-policy"),
    "amplification": ("reference", "no-amplification"),
    "recency": ("recency", "reference"),
}
STUDENTS = ("reference", "no-knowledge", "no-policy", "no-amplification", "recency")


def sign_test(a: list, b: list) -> dict:
    """a vs b on the same tasks: wins (a solves, b does not), losses, and the exact two-sided binomial p."""
    if len(a) != len(b):
        raise ValueError(f"different task counts ({len(a)} vs {len(b)}): not the same tasks")
    wins = sum(1 for x, y in zip(a, b) if x and not y)
    losses = sum(1 for x, y in zip(a, b) if y and not x)
    n = wins + losses
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / 2 ** n)
    return {"wins": wins, "losses": losses, "p": p}


def _row(name: str, s: dict, depths: list[str], extra: str = "") -> str:
    return (f"| {name} | {s['overall']:.3f} | " + " | ".join(f"{s['by_depth'].get(d, float('nan')):.2f}" for d in depths)
            + f" |{extra}")


def leads(folder: Path) -> tuple[dict, list[str]]:
    reports = {}
    for arm in STUDENTS:
        found = sorted(folder.glob(f"*-experience-{arm}/report.json"))
        if found:
            reports[arm] = json.loads(found[0].read_text())
    if "reference" not in reports:
        raise SystemExit(f"no reference student under {folder}")
    prints = {arm: r.get("tasks_fingerprint") for arm, r in reports.items()}
    if len(set(prints.values())) != 1:
        raise SystemExit(f"the students were judged on different tasks: {prints}")
    base = reports["reference"]["base"]
    depths = sorted(base["by_depth"], key=int)
    tests = {k: sign_test(reports[a]["student"]["solved"], reports[b]["student"]["solved"])
             for k, (a, b) in LEADS.items() if a in reports and b in reports}
    adj = holm({k: t["p"] for k, t in tests.items()})
    out = {"tasks": len(base["solved"]), "tasks_fingerprint": prints["reference"], "leads": {}}
    for k in LEADS:
        if k not in tests:
            out["leads"][k] = {"verdict": "not run"}
            continue
        t = tests[k]
        sig = adj[k] < 0.05 and t["wins"] > t["losses"]
        out["leads"][k] = {**t, "p_holm": adj[k], "verdict": "SIGNIFICANT" if sig else "not significant"}
    out["pass_at_k"] = {"base": base, **{arm: r["student"] for arm, r in reports.items()}}
    out["split"] = {arm: r.get("split", {}).get("student") for arm, r in reports.items()}
    out["split"]["base"] = reports["reference"].get("split", {}).get("base")
    lines = ["# The four leads at the model level (students judged no-library/no-search on the same tasks)", "",
             f"{out['tasks']} tasks (fingerprint {out['tasks_fingerprint']}), pass@k by depth. covered/uncovered: "
             "pass@k on tasks whose program is / is not in that student's own training experience (recall vs "
             "generalisation; the base row uses the reference's).", "",
             "| model | overall | " + " | ".join(f"d{d}" for d in depths) + " | covered | uncovered |",
             "| --- | --- | " + " | ".join("---" for _ in depths) + " | --- | --- |"]
    for name, s in out["pass_at_k"].items():
        sp = out["split"].get(name) or {}
        extra = (f" {sp['covered']:.2f} | {sp['uncovered']:.2f} |" if sp else " | |")
        lines.append(_row(name, s, depths, extra))
    lines += ["", "| lead | comparison | wins/losses | p (exact) | p (Holm) | verdict |", "| --- | --- | --- | --- | --- | --- |"]
    for k, (a, b) in LEADS.items():
        r = out["leads"][k]
        if "p" in r:
            lines.append(f"| {k} | {a} - {b} | {r['wins']}/{r['losses']} | {r['p']:.4f} | {r['p_holm']:.4f} | "
                         f"**{r['verdict']}** |")
        else:
            lines.append(f"| {k} | {a} - {b} | | | | {r['verdict']} |")
    return out, lines


def selfteach(folder: Path) -> tuple[dict, list[str]]:
    from medha.compounding.expert import selfteach_verdict

    j = folder / "judge" / "judge.json"
    if not j.exists():
        raise SystemExit(f"no judge.json under {folder}: the run did not reach its judge")
    judged = json.loads(j.read_text())
    scores = judged["scores"]
    gens = sorted((n for n in scores if n.startswith("g") and n[1:].isdigit()), key=lambda n: int(n[1:]))
    if not gens:
        raise SystemExit("no generation was judged")
    summary = json.loads((folder / "summary.json").read_text()) if (folder / "summary.json").exists() else {}
    v = selfteach_verdict(scores, gens)
    first, last = gens[0], gens[-1]
    pairs = [(last, first), (last, "frozen"), (first, "base"), (last, "base")]
    tests = {f"{a} - {b}": sign_test(scores[a]["solved"], scores[b]["solved"])
             for a, b in pairs if a in scores and b in scores and a != b}
    depths = sorted(scores["base"]["by_depth"], key=int)
    out = {"tasks": judged.get("tasks"), "tasks_fingerprint": judged.get("tasks_fingerprint"), "generations": gens,
           "verdict": v, "sign_tests": tests,
           "summary": {k: summary[k] for k in summary if k not in ("scores", "verdict")}}
    lines = ["# Self-teaching over generations (expert iteration) vs the frozen control", "",
             f"{out['tasks']} fresh tasks of the final world, pass@{judged.get('k')} with no library and no search.", "",
             "| model | overall | " + " | ".join(f"d{d}" for d in depths) + " | reach |",
             "| --- | --- | " + " | ".join("---" for _ in depths) + " | --- |"]
    for name in ["base", *gens, "frozen"]:
        if name in scores:
            lines.append(_row(name, scores[name], depths, f" {scores[name]['reach']} |"))
    lines += ["", f"- growth ({last} >= {first} + 0.05): **{'yes' if v['growth'] else 'no'}**",
              f"- compounding ({last} >= frozen + 0.05): **{'yes' if v['compounding'] else 'no'}**",
              f"- verdict: **{'PASS' if v['pass'] else 'FAIL'}** (monotone over generations: {v['monotone']})", "",
              "| comparison | wins/losses | p (exact, two-sided) |", "| --- | --- | --- |"]
    lines += [f"| {k} | {t['wins']}/{t['losses']} | {t['p']:.4f} |" for k, t in tests.items()]
    return out, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("study", choices=("leads", "selfteach"))
    ap.add_argument("folder")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out, lines = (leads if a.study == "leads" else selfteach)(Path(a.folder))
    dest = Path(a.out)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "verdicts.json").write_text(json.dumps(out, indent=1, default=str))
    (dest / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
