"""The pooled verdict of the self-play study (research/UNBOUNDED.md section 21), from scripts/run/run_selfplay.py reports.

    python scripts/eval/selfplay_report.py runs/*/results/selfplay/qwen3-4b-*/report.json --out /tmp/selfplay-4b

Give one model size's reports at a time (the 4B seeds decide the headline; the three 14B families its replication).

Pre-registered (written 14 Dec with the code, before any self-play run). Replicates are seeds (4B) or model families (14B).
On the yardstick scored after the last round -- the EXTERNAL benchmark (BIG-bench list_functions) when it was scored,
else the held-out world tasks -- task by task, pooled over replicates:

  H1 learner   grpo-world      beats sft-world        (RL on graded verdicts beats expert iteration, same rollouts)
  H2 supply    grpo-selfplay   beats grpo-world       (the model's own tasks add to our world's)
  H3 beyond    grpo-selfplay   beats grpo-library     (a supply that leaves the library beats one that recombines it)
  H4 growth    grpo-selfplay   beats its own base     (round 0: the yardstick improved at all)

Exact two-sided sign test on tasks exactly one side solves; Holm across H1-H4; SIGNIFICANT if Holm p < 0.05 and wins
exceed losses, and ahead in at least 2 of 3 replicates. HEADLINE ("a model that proposes its own tasks and learns from the
verifier improves on a benchmark it was not built for, beyond what our world and its library give") needs H2 and H4
significant on the external benchmark. A missing arm or replicate fails what needs it. Reported, not decided on: the
held-out world tasks, per-round curves, the proposals' funnel (asked / valid / new / learnable), samples spent per arm.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from medha.core.stats import holm, sign_test  # noqa: E402

HYPOTHESES = {"H1 learner": ("grpo-world", "sft-world"), "H2 supply": ("grpo-selfplay", "grpo-world"),
              "H3 beyond": ("grpo-selfplay", "grpo-library"), "H4 growth": ("grpo-selfplay", "base")}
# the amended study (research/UNBOUNDED.md 21b): two arms, Holm over H2 and H4
AMENDED = {"H2 supply": ("grpo-anchored", "grpo-world-v2"), "H4 growth": ("grpo-anchored", "base")}
BASE_ARM = {"main": "grpo-selfplay", "amended": "grpo-anchored"}
MODE = {"name": "main"}


def load(paths: list[Path]) -> dict:
    """replicate -> arm -> {"final": eval, "base": eval at round 0, "report": report}. The replicate is (model, seed)."""
    out: dict = defaultdict(dict)
    for p in paths:
        r = json.loads(Path(p).read_text())
        evals = [x["eval"] for x in r["rounds"] if x.get("eval")]
        if not evals:
            continue
        rep = f"{r['model']}|s{r['seed']}"
        out[rep][r["arm"]] = {"final": evals[-1], "base": evals[0] if r["rounds"][0]["round"] == -1 else None,
                              "report": r}
    return dict(out)


def solved(rep: dict, arm: str, kind: str) -> list | None:
    if arm == "base":
        src = rep.get(BASE_ARM[MODE["name"]], {}).get("base")
    else:
        src = rep.get(arm, {}).get("final")
    return (src or {}).get(kind, {}).get("solved")


def verdict(reps: dict, kind: str, expected: int = 3) -> dict:
    tests, ahead = {}, {}
    for h, (a, b) in (AMENDED if MODE["name"] == "amended" else HYPOTHESES).items():
        xa, xb, per = [], [], []
        for rep in reps.values():
            sa, sb = solved(rep, a, kind), solved(rep, b, kind)
            if sa is None or sb is None or len(sa) != len(sb):
                per.append(None)
                continue
            xa += sa
            xb += sb
            per.append(sum(sa) > sum(sb))
        tests[h] = {**sign_test(xa, xb), "n": len(xa), "a": a, "b": b}
        ahead[h] = per
    adj = holm({h: t["p"] for h, t in tests.items()})
    complete = len(reps) >= expected
    sig = {h: complete and adj[h] < 0.05 and t["wins"] > t["losses"] and sum(x is True for x in ahead[h]) >= 2
           for h, t in tests.items()}
    return {"tests": tests, "holm": adj, "ahead": ahead, "significant": sig, "complete": complete}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reports", nargs="+", type=Path)
    ap.add_argument("--replicates", type=int, default=3)
    ap.add_argument("--amended", action="store_true", help="the amended two-arm study (section 21b)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    MODE["name"] = "amended" if a.amended else "main"
    lead = BASE_ARM[MODE["name"]]
    reps = load(a.reports)
    has_ext = any(solved(r, lead, "external") for r in reps.values())
    decide = "external" if has_ext else "heldout"
    v = {k: verdict(reps, k, a.replicates) for k in ("external", "heldout")
         if any(solved(r, arm, k) for r in reps.values() for arm in (lead, "grpo-world", "grpo-world-v2"))}
    main_v = v.get(decide, {"significant": {}})
    headline = decide == "external" and main_v["significant"].get("H2 supply") and main_v["significant"].get("H4 growth")
    lines = [f"# Self-play study: {len(reps)} replicate(s); decided on the {decide} yardstick", ""]
    for kind, vv in v.items():
        lines += [f"## {kind}", "", "| hypothesis | a vs b | wins / losses | p | p (Holm) | ahead per replicate | verdict |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for h, t in vv["tests"].items():
            per = " ".join({True: "yes", False: "no", None: "-"}[x] for x in vv["ahead"][h])
            lines.append(f"| {h} | {t['a']} vs {t['b']} | {t['wins']} / {t['losses']} | {t['p']:.4f} | "
                         f"{vv['holm'][h]:.4f} | {per} | {'SIGNIFICANT' if vv['significant'][h] else 'not significant'} |")
        lines.append("")
    lines += [f"**Headline: {'MADE' if headline else 'NOT MADE'}**" +
              ("" if decide == "external" else " (no external benchmark was scored: the headline needs it)"), ""]
    # learning curves (reported, not decided on: research/UNBOUNDED.md 21b): the yardstick after 0, the checkpoints, and
    # all rounds, per arm and replicate, and the second half's gain pooled over replicates (sign test, final vs half-way)
    curve_lines, halves = [], {}
    for rep, arms in reps.items():
        for arm, d in sorted(arms.items()):
            cv = d["report"].get("curve") or []
            if len(cv) < 3:
                continue
            pts = ", ".join(f"r{c['rounds']}: " + " / ".join(f"{k} {v['pass']:.3f}" for k, v in c["eval"].items())
                            for c in cv)
            curve_lines.append(f"- {rep} {arm}: {pts}")
            kind = decide if decide in cv[-1]["eval"] else next(iter(cv[-1]["eval"]))
            mid, end = cv[-2]["eval"].get(kind), cv[-1]["eval"].get(kind)
            if mid and end and len(mid["solved"]) == len(end["solved"]):
                h = halves.setdefault(arm, ([], []))
                h[0].extend(end["solved"])
                h[1].extend(mid["solved"])
    if curve_lines:
        lines += ["## Learning curves (reported, not decided on)", ""] + curve_lines + [""]
        for arm, (end, mid) in sorted(halves.items()):
            t = sign_test(end, mid)
            lines.append(f"- {arm}, the second half's gain on {decide} (final vs half-way, pooled): {t['wins']} / "
                         f"{t['losses']}, p = {t['p']:.4f}")
        lines.append("")
    for rep, arms in reps.items():
        for arm, d in sorted(arms.items()):
            rs = d["report"]["rounds"]
            funnel = [x.get("proposals") for x in rs if x.get("proposals")]
            spent = sum(x.get("samples", 0) for x in rs)
            lines.append(f"- {rep} {arm}: samples {spent}" + (f", proposals (last round) {funnel[-1]}" if funnel else ""))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "verdicts.json").write_text(json.dumps({"decided_on": decide, "verdicts": v, "headline": bool(headline)},
                                                  indent=1, default=str))
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
