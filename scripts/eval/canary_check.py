"""Did the self-play canary go through every path a long arm uses? Exit 0 if so, 1 with the failed checks if not.

    python scripts/eval/canary_check.py --selfplay runs/selfplay2-canary-<stamp>/results/selfplay/qwen3-4b-grpo-anchored-s1

Scores are not checked: the canary is too small to mean anything about learning.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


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
    folder = Path([a for a in sys.argv[1:] if a != "--selfplay"][0])     # --selfplay: accepted, the only mode now
    failed = check_selfplay(folder)
    print(("CANARY PASSED: every path ran") if not failed else "CANARY FAILED:\n- " + "\n- ".join(failed))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
