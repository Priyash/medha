"""A memory-guarded job queue for long CPU jobs on this Mac (numpy work; the GPU is not used).

    python scripts/infra/memqueue.py JOBS.txt --max-jobs 4 --min-free-pct 30 --pause-pct 15 --log Q.log

JOBS.txt holds one shell command per line (blank lines and # comments skipped). A job starts only while fewer than
--max-jobs run AND the system-wide free-memory percentage (macOS `memory_pressure`) is at least --min-free-pct. If it
falls below --pause-pct, the most recently started job is paused (SIGSTOP) until it recovers above --min-free-pct
(SIGCONT), so the machine never swaps hard. Each job runs with single-threaded BLAS. Lines already done (exit 0, recorded
in the log) are skipped on a restart.
"""
from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path


def free_pct() -> float:
    try:
        out = subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=30, check=False).stdout
        m = re.search(r"free percentage:\s*(\d+)%", out)
        if m:
            return float(m.group(1))
    except (OSError, subprocess.SubprocessError):
        pass
    return 100.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs")
    ap.add_argument("--max-jobs", type=int, default=4)
    ap.add_argument("--min-free-pct", type=float, default=30.0)
    ap.add_argument("--pause-pct", type=float, default=15.0)
    ap.add_argument("--poll-s", type=float, default=30.0)
    ap.add_argument("--log", default="memqueue.log")
    a = ap.parse_args()
    log = Path(a.log)
    done = set()
    if log.exists():
        done = {ln.split("DONE ", 1)[1].strip() for ln in log.read_text().splitlines() if "DONE " in ln}
    cmds = [ln.strip() for ln in Path(a.jobs).read_text().splitlines()
            if ln.strip() and not ln.strip().startswith("#") and ln.strip() not in done]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")

    def say(msg):
        with log.open("a") as f:
            f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")

    running: list[tuple[subprocess.Popen, str]] = []
    paused: list[subprocess.Popen] = []
    say(f"start: {len(cmds)} jobs, max {a.max_jobs}, start if free >= {a.min_free_pct}%, pause below {a.pause_pct}%")
    while cmds or running:
        for p, c in list(running):
            if p.poll() is not None:
                running.remove((p, c))
                if p in paused:
                    paused.remove(p)
                say(f"{'DONE' if p.returncode == 0 else f'FAIL({p.returncode})'} {c}")
        fp = free_pct()
        if fp < a.pause_pct:
            live = [p for p, _ in running if p not in paused]
            if live:
                live[-1].send_signal(signal.SIGSTOP)
                paused.append(live[-1])
                say(f"memory free {fp:.0f}% < {a.pause_pct}%: paused pid {live[-1].pid}")
        elif paused and fp >= a.min_free_pct:
            p = paused.pop()
            p.send_signal(signal.SIGCONT)
            say(f"memory free {fp:.0f}%: resumed pid {p.pid}")
        elif cmds and len(running) < a.max_jobs and not paused and fp >= a.min_free_pct:
            c = cmds.pop(0)
            p = subprocess.Popen(c, shell=True, env=env)
            running.append((p, c))
            say(f"started pid {p.pid} (free {fp:.0f}%): {c}")
            time.sleep(min(a.poll_s, 15))   # let the new job allocate before memory is re-read for the next
            continue
        time.sleep(a.poll_s)
    say("all jobs finished")


if __name__ == "__main__":
    sys.exit(main())
