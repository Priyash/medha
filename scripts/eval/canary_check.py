"""Did the 14B canary go through every path a 14B run adds? Exit 0 if so, 1 with the failed checks if not.

    python scripts/eval/canary_check.py runs/selfteach-14b-canary-<stamp>/results/selfteach/qwen3-14b-g2-s1
    python scripts/eval/canary_check.py --selfplay runs/selfplay-canary-<stamp>/results/selfplay/qwen3-4b-grpo-selfplay-az-s1

Checks (written 14 Dec with the rung, before it ran): the run was not stopped; every generation, the frozen and
the dreams control were distilled; every compile report and the judge record NF4 weights (QLoRA); the judge scored
the base, every generation and both controls on the same tasks with coverage flags; and the generation-2 CAC run,
which served the generation-1 student from NF4 weights through vLLM's LoRA kernels, wrote its record. Scores are
not checked: the canary is too small to mean anything about learning.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def check(folder: Path) -> list[str]:
    failed = []
    summary = folder / "summary.json"
    if not summary.exists():
        return [f"no {summary}"]
    s = json.loads(summary.read_text())
    if s.get("stopped"):
        failed.append(f"stopped: {s['stopped']}")
    gens = [g["generation"] for g in s.get("generations", [])]
    if not gens:
        failed.append("no generation completed")
    for name in [f"g{g}" for g in gens] + ["frozen", "dreams"]:
        rep = folder / name / "report.json"
        if not rep.exists():
            failed.append(f"{name}: not distilled ({rep} missing)")
            continue
        place = json.loads(rep.read_text()).get("placement") or {}
        if place.get("weights") != "nf4":
            failed.append(f"{name}: trained with weights {place.get('weights')!r}, not nf4")
    judge = folder / "judge" / "judge.json"
    if not judge.exists():
        failed.append("the judge did not run")
    else:
        j = json.loads(judge.read_text())
        want = {"base", *[f"g{g}" for g in gens], "frozen", "dreams"}
        missing = want - set(j.get("scores", {}))
        if missing:
            failed.append(f"the judge did not score {sorted(missing)}")
        if not j.get("covered"):
            failed.append("the judge has no coverage flags")
        if (j.get("placement") or {}).get("weights") != "nf4":
            failed.append(f"the judge ran with weights {(j.get('placement') or {}).get('weights')!r}, not nf4")
        lens = {len(v.get("solved", [])) for v in j.get("scores", {}).values()}
        if len(lens) > 1:
            failed.append(f"models were judged on different task counts {sorted(lens)}")
    later = [g for g in gens if g > 1]
    for g in later:
        if not list((folder / f"g{g}-cac").glob("cac__s*.json")):
            failed.append(f"generation {g}: no CAC record (the student was not served in the loop)")
    if not later:
        failed.append("no generation ran the student inside the loop")
    return failed


def check_selfplay(folder: Path) -> list[str]:
    """The self-play canary (written 14 Dec with the rung): the run wrote its report and adapter; the proposer was asked
    and its funnel recorded; every round took its updates; the yardstick (held-out world tasks and list_functions) was
    scored on the base and on the adapter by the batched judge, on the same tasks."""
    rep = folder / "report.json"
    if not rep.exists():
        return [f"no {rep}"]
    r = json.loads(rep.read_text())
    failed = [] if (folder / "adapter").exists() else ["no adapter saved"]
    rounds = r.get("rounds", [])
    if not rounds or rounds[0].get("round") != -1:
        failed.append("the base was not scored (no round -1)")
    trained = [x for x in rounds if x.get("round", -1) >= 0]
    if not trained or not all(x.get("steps") for x in trained):
        failed.append("a round took no updates")
    if not any((x.get("proposals") or {}).get("asked") for x in trained):
        failed.append("the proposer was never asked")
    valid = sum((x.get("proposals") or {}).get("valid", 0) for x in trained)
    new = sum((x.get("proposals") or {}).get("new", 0) for x in trained)
    if valid and new / valid < 0.25:       # 14 Dec canary: 3 new of 24 valid from one prompt -- a supply of repeats
        failed.append(f"only {new} of {valid} valid proposals were new: the supply is mostly repeats")
    if any(st.get("nonfinite") for x in trained for st in x.get("steps", [])):
        failed.append("an update had a non-finite gradient (fp16 overflow): skipped, but it must not happen in a canary")
    if (r.get("ended") or {}).get("crashed"):
        failed.append(f"the run crashed: {r['ended']['crashed']}")
    roll = r.get("rollouts") or {}
    if roll.get("engine") == "vllm":
        updates = sum(1 for x in trained for st in x.get("steps", []) if st.get("groups"))
        if roll.get("adapter_loads", 0) < updates:
            failed.append(f"the rollout server loaded {roll.get('adapter_loads', 0)} adapters for {updates} updates")
        if any(st.get("entropy", 0) <= 0 for x in trained for st in x.get("steps", []) if st.get("groups")):
            failed.append("an update recorded no policy entropy")
    want_curve = (r.get("settings") or {}).get("checkpoint_every")
    if want_curve:                            # the learning curve: base, at least one checkpoint, the final adapter
        cv = r.get("curve") or []
        if len(cv) < 3 or [c["rounds"] for c in cv] != sorted(c["rounds"] for c in cv):
            failed.append(f"the learning curve has {len(cv)} points (base, a checkpoint and the final are needed)")
    first, last = (rounds[0].get("eval") or {}) if rounds else {}, (rounds[-1].get("eval") or {}) if rounds else {}
    for kind in ("heldout", "external"):
        if kind not in first or kind not in last:
            failed.append(f"the yardstick's {kind} part was not scored on both the base and the adapter")
        elif len(first[kind]["solved"]) != len(last[kind]["solved"]):
            failed.append(f"base and adapter were scored on different {kind} tasks")
    return failed


def main():
    selfplay = sys.argv[1] == "--selfplay"
    folder = Path(sys.argv[2] if selfplay else sys.argv[1])
    failed = check_selfplay(folder) if selfplay else check(folder)
    print(("CANARY PASSED: every path ran") if not failed else "CANARY FAILED:\n- " + "\n- ".join(failed))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
