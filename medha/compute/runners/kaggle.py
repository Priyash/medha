"""Kaggle: free "GPU T4 x2" sessions, driven through Kaggle's own command-line tool.

Limits of a Kaggle account: about 30 GPU hours a week, at most 2 GPU sessions running at once, and 12 hours
per session. Lessons from running the Mochizuki pipeline on the same account (late Nov 2026):
  - a push naming an accelerator (--accelerator NvidiaTeslaT4) sat in Kaggle's queue for hours, while the
    same push with only enable_gpu started at once on "GPU T4 x2"; so no accelerator is named here;
  - a push is refused outright when the account already runs 2 GPU sessions ("Maximum batch GPU session
    count of 2 reached") or has no GPU quota left: that is the signal to fall back to another backend;
  - right after a push, `kernels status` can still describe the previous version, so a finished state is
    only believed once this version has been seen queued or running, or its own output names this run.
Credentials: KAGGLE_USERNAME plus KAGGLE_API_TOKEN (or a legacy KAGGLE_KEY), read by the kaggle CLI itself.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tarfile
import time
from dataclasses import dataclass, field
from pathlib import Path

SESSION_LIMIT_H = 12.0
TERMINAL = ("complete", "error", "cancelled")


class KaggleCLI:
    """The `kaggle` command. `run` never raises: (exit code, stdout+stderr)."""

    def __init__(self, exe: str = "kaggle", env: dict | None = None):
        self.exe, self.env = exe, env

    def run(self, args: list[str], timeout: float = 300) -> tuple[int, str]:
        if not shutil.which(self.exe):
            return 127, f"the {self.exe} command is missing: pip install 'kaggle>=1.7' six"
        try:
            r = subprocess.run([self.exe, *args], capture_output=True, text=True, timeout=timeout, env=self.env,
                               check=False)
            return r.returncode, (r.stdout or "") + (r.stderr or "")
        except subprocess.TimeoutExpired:
            return 124, f"kaggle {' '.join(args[:2])} timed out after {timeout:.0f} s"


def parse_status(code: int, out: str) -> str:
    """One of queued, running, complete, error, cancelled, missing, unknown."""
    low = out.lower()
    if code != 0:
        return "missing" if any(w in low for w in ("404", "not found", "wrong kernel slug")) else "unknown"
    m = re.search(r'has status "([^"]+)"', out)
    s = (m.group(1) if m else out).lower()
    for word, st in (("complete", "complete"), ("error", "error"), ("cancel", "cancelled"),
                     ("running", "running"), ("queued", "queued")):
        if word in s:
            return st
    return "unknown"


def parse_gpu_hours_left(out: str) -> float | None:
    """`kaggle quota -v` prints lines like `GPU,12.3h,17.7h` (used, left)."""
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if parts and parts[0].upper() == "GPU" and len(parts) >= 3:
            try:
                return float(parts[2].rstrip("h"))
            except ValueError:
                return None
    return None


@dataclass
class KaggleOutcome:
    state: str                      # complete | error | cancelled | running | queued | refused | missing | unknown
    ref: str = ""
    message: str = ""
    seen: list[str] = field(default_factory=list)
    status: dict = field(default_factory=dict)      # the job's status.json, once collected
    results: Path | None = None                      # results.tar.gz, once collected


def kaggle_slug(name: str) -> str:
    """Kaggle's slug of a title: lower-case, runs of characters outside [a-z0-9-] become one hyphen, no edge hyphens."""
    return re.sub(r"-{2,}", "-", re.sub(r"[^a-z0-9-]+", "-", name.lower())).strip("-")


class KaggleRunner:
    def __init__(self, cli: KaggleCLI, username: str, prefix: str = "medha", poll_s: float = 30,
                 sleep=time.sleep, clock=time.time, log=print):
        if not username:
            raise ValueError("a Kaggle username is needed (secret KAGGLE_USERNAME)")
        self.cli, self.username, self.prefix = cli, username, prefix
        self.poll_s, self.sleep, self.clock, self.log = poll_s, sleep, clock, log

    def ref(self, rung: str) -> str:
        """The kernel's id, as Kaggle stores it. Kaggle derives the slug from the title, lower-case with every character
        outside [a-z0-9-] replaced by a hyphen: rung 'struct-6.4bs-next' becomes 'medha-struct-6-4bs-next'. Using the
        raw rung name (with its dots) made every status and output query after a push miss the kernel ('unknown'),
        although the run itself went ahead (22 Dec 2026)."""
        return f"{self.username}/{kaggle_slug(f'{self.prefix}-{rung}')}"

    def ready(self, hours_needed: float) -> tuple[bool, str]:
        """Signed in, enough weekly GPU time left, and the run fits one 12-hour session. Free to ask."""
        if hours_needed > SESSION_LIMIT_H - 0.5:
            return False, f"needs ~{hours_needed:.1f} h, more than one Kaggle session ({SESSION_LIMIT_H:.0f} h)"
        code, out = self.cli.run(["kernels", "list", "--mine", "--page-size", "1"], timeout=120)
        if code != 0:
            return False, f"Kaggle sign-in failed: {out.strip()[-300:]}"
        code, out = self.cli.run(["quota", "-v"], timeout=120)
        left = parse_gpu_hours_left(out) if code == 0 else None
        if left is not None and left < hours_needed:
            return False, f"only {left:.1f} GPU hours left this week, the run needs ~{hours_needed:.1f}"
        return True, (f"{left:.1f} GPU hours left this week" if left is not None else "GPU quota not readable")

    def submit(self, rung: str, script: str, timeout_s: int, workdir: Path) -> KaggleOutcome:
        ref = self.ref(rung)
        folder = workdir / "kaggle-push"
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        (folder / "medha_job.py").write_text(script)
        slug = ref.split("/", 1)[1]
        (folder / "kernel-metadata.json").write_text(json.dumps({
            "id": ref, "title": slug, "code_file": "medha_job.py", "language": "python", "kernel_type": "script",
            "is_private": "true", "enable_gpu": "true", "enable_tpu": "false", "enable_internet": "true",
            "dataset_sources": [], "competition_sources": [], "kernel_sources": [], "model_sources": []}, indent=1))
        timeout_s = int(min(timeout_s, SESSION_LIMIT_H * 3600))
        code, out = self.cli.run(["kernels", "push", "-p", str(folder), "-t", str(timeout_s)], timeout=600)
        text = out.strip()
        if code != 0 or "error" in text.lower() or "maximum" in text.lower():
            return KaggleOutcome("refused", ref, f"push refused: {text[-400:]}")
        self.log(f"kaggle: pushed {ref} (run timeout {timeout_s // 60} min)")
        return KaggleOutcome("queued", ref, text[-200:])

    def watch(self, ref: str, until: tuple[str, ...], patience_s: float, seen: list[str] | None = None) -> KaggleOutcome:
        """Poll until a state in `until` (a finished state counts only once this version was seen queued or
        running) or until patience runs out; then the last state seen."""
        seen = list(seen or [])
        end, state = self.clock() + patience_s, "unknown"
        while True:
            state = parse_status(*self.cli.run(["kernels", "status", ref], timeout=120))
            if not seen or seen[-1] != state:
                seen.append(state)
                self.log(f"kaggle: {ref} is {state}")
            fresh = any(s in ("queued", "running") for s in seen)
            if state in until and (state not in TERMINAL or fresh):
                return KaggleOutcome(state, ref, seen=seen)
            if self.clock() >= end:
                return KaggleOutcome(state, ref, "still waiting when patience ran out", seen=seen)
            self.sleep(self.poll_s)

    def withdraw(self, ref: str) -> KaggleOutcome:
        """Delete one of Medha's own notebooks while it is queued or running, freeing the account's GPU session
        (Kaggle allows 2 batch sessions, and a queued run holds one). Refuses anything else: another project's
        notebook, or a run that already finished (its output may not have been collected)."""
        if not ref.startswith(f"{self.username}/{self.prefix}-"):
            return KaggleOutcome("refused", ref, f"not one of Medha's notebooks ({self.prefix}-*): left alone")
        state = parse_status(*self.cli.run(["kernels", "status", ref], timeout=120))
        if state not in ("queued", "running"):
            return KaggleOutcome("refused", ref, f"status {state}: only a queued or running notebook is withdrawn")
        code, out = self.cli.run(["kernels", "delete", ref, "-y"], timeout=120)
        if code != 0 or "error" in out.lower():
            return KaggleOutcome("error", ref, f"delete failed: {out.strip()[-300:]}")
        self.log(f"kaggle: withdrew {ref} (was {state})")
        return KaggleOutcome("cancelled", ref, f"deleted while {state}")

    def collect(self, ref: str, dest: Path, run_name: str, rung: str = "") -> KaggleOutcome:
        """Download the notebook's output; the outcome reads the job's own status.json, and only if it
        belongs to this run (a stale version's output is not taken for this one). A run_name that is just the rung's
        name (or empty) means "the rung's latest run": the output is taken if its status.json names that rung (a
        notebook holds only its latest version's output). Before 23 Dec 2026 that case was refused, so a collect
        without the timestamped run name from the launch summary always ended 'unknown'."""
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True)
        code, out = self.cli.run(["kernels", "output", ref, "-p", str(dest), "-o", "-q"], timeout=1800)
        tgz = next(dest.rglob("results.tar.gz"), None)
        status = {}
        if tgz is not None:
            try:
                with tarfile.open(tgz) as t:
                    f = t.extractfile("status.json")
                    status = json.loads(f.read()) if f else {}
            except (tarfile.TarError, KeyError, ValueError):
                status = {}
        if not status:
            f = next(dest.rglob("status.json"), None)
            status = json.loads(f.read_text()) if f else {}
        latest = bool(rung) and run_name in ("", rung) and status.get("rung") == rung
        if status and status.get("run_name") != run_name and not latest:
            return KaggleOutcome("unknown", ref, f"the output belongs to run {status.get('run_name')!r}, not {run_name!r}")
        if code != 0 and not status:
            return KaggleOutcome("unknown", ref, f"output download failed: {out.strip()[-300:]}")
        state = ("complete" if status.get("ok") else "error") if status.get("finished") else "unknown"
        return KaggleOutcome(state, ref, status.get("error", ""), status=status, results=tgz)


__all__ = ["SESSION_LIMIT_H", "KaggleCLI", "KaggleOutcome", "KaggleRunner", "parse_gpu_hours_left", "parse_status"]
