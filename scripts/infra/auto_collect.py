"""Collect every finished Kaggle run that was launched and not yet collected (the gpu-collect workflow runs this on a timer).

    python scripts/infra/auto_collect.py --results <checkout of the gpu-results branch> --workdir gpu-run

A launch writes runs/<run-name>/launch.json to the gpu-results branch with state "running" or "queued"; a collect replaces
it with the finished run (status.json, logs, results). Here every run still in the first state is collected with
scripts/infra/gpu_run.py collect (a short wait: a run still going is left for the next tick). Prints the run names whose
results are now in <workdir>/out/<run-name>, one per line, for the workflow to publish. Nothing is relaunched, and a run
that ended in error is collected too, so its logs are published.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def pending(results: Path, rungs) -> list[tuple[str, str]]:
    """(run name, rung) of every Kaggle run launched and not collected. The rung is the run name without its launch
    stamp (gpu-run names runs <rung>-YYYYmmdd-HHMMSS); a name that maps to no rung is skipped, never guessed."""
    out = []
    for f in sorted((results / "runs").glob("*/launch.json")):
        name = f.parent.name
        try:
            launch = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if (f.parent / "status.json").exists() or launch.get("backend") != "kaggle":
            continue
        if launch.get("state") not in ("running", "queued"):
            continue
        rung = re.sub(r"-\d{8}-\d{6}$", "", name)
        if rung in rungs:
            out.append((name, rung))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, type=Path, help="a checkout of the gpu-results branch")
    ap.add_argument("--workdir", default="gpu-run")
    ap.add_argument("--wait-minutes", type=float, default=1)
    a = ap.parse_args()
    from medha.compute import RUNGS
    for name, rung in pending(a.results, RUNGS):
        r = subprocess.run([sys.executable, str(ROOT / "scripts/infra/gpu_run.py"), "collect", "--rung", rung,
                            "--run-name", name, "--wait-minutes", str(a.wait_minutes), "--workdir", a.workdir],
                           capture_output=True, text=True)
        out = Path(a.workdir) / "out" / name / "launch.json"
        state = json.loads(out.read_text()).get("state") if out.exists() else None
        print(f"[auto-collect] {name}: {state or 'no answer'}", file=sys.stderr)
        if state and state not in ("running", "queued"):
            print(name)                       # finished (complete or not): publish it
        elif r.returncode not in (0,) and not state:
            print(r.stdout[-500:] + r.stderr[-500:], file=sys.stderr)


if __name__ == "__main__":
    main()
