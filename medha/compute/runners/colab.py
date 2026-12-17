"""Colab: prepaid compute units on the owner's Google account, driven by google-colab-cli signed in with
application-default credentials (secret COLAB_ADC_JSON), the same way the Mochizuki pipeline does it.

Money guards, all before or around the one thing that bills (a VM that is up):
  - the run needs a balance of at least `min_balance` plus its own cap (`max_units`) before any VM is asked for;
  - the run's length is capped so it cannot cost more than `max_units` at the VM's rate (and never outlives
    the GitHub job that watches it); the job inside the VM also gives the VM back by itself past that time;
  - the VM is always stopped at the end, whatever happened, and checked gone;
  - a GPU VM that came up late, after its request had given up, is stopped only if it is certainly this run's
    (a new endpoint with the GPU this run asked for); nothing else on the account is ever touched.
Sharing the account with Mochizuki: Mochizuki's runner stops every GPU VM on the account it did not start
when it begins a batch. So this runner does not start while another GPU VM is up on the account (it would
be stopped mid-run), and a run that loses its VM anyway keeps every step finished before (results are packed
after each step and fetched on the way out).
Measured rates on this account (Dec 2026): T4 1.24-1.40 units/h, L4 2.81. A100, L4 and G4 are often not
available ("Bad Gateway" after minutes of waiting); H100 is not offered to the account.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

RATES = {"T4": 1.40, "L4": 2.81, "G4": 6.0, "A100": 6.0}    # units per hour; unmeasured ones on the high side
REMOTE_OUT = "/content/medha-out"
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")


def clean(text: str) -> str:
    """No colour codes, and never the account's e-mail address: Actions logs can be public."""
    return _EMAIL.sub("<account>", _ANSI.sub("", text or ""))


class ColabCLI:
    """The `colab` command, signed in with application-default credentials."""

    _PY = ("import json,sys\n"
           "from colab_cli.auth import AuthProvider, get_credentials\n"
           "from colab_cli.client import Client, Prod\n"
           "c = Client(Prod(), get_credentials(None, provider=AuthProvider.ADC))\n"
           "if sys.argv[1] == 'list':\n"
           "    print(json.dumps([{'endpoint': a.endpoint, 'accelerator': str(a.accelerator.value)}"
           " for a in c.list_assignments()]))\n"
           "else:\n"
           "    c.unassign(sys.argv[2]); print('unassigned')\n")

    def __init__(self, exe: str = "colab", auth: str = "adc", env: dict | None = None):
        self.exe, self.auth, self.env = exe, auth, env

    def run(self, args: list[str], timeout: float = 600) -> tuple[int, str]:
        try:
            r = subprocess.run([self.exe, "--auth", self.auth, *args], capture_output=True, text=True,
                               timeout=timeout, env=self.env, check=False)
            return r.returncode, clean((r.stdout or "") + (r.stderr or ""))
        except subprocess.TimeoutExpired as e:
            out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            return 124, clean(f"timed out after {timeout:.0f} s: {out[-300:]}")
        except FileNotFoundError:
            return 127, f"the {self.exe} command is missing: pip install google-colab-cli"

    def stream(self, args: list[str], deadline: float, on_line=None) -> tuple[int, str]:
        """A long command, echoed line by line, killed at `deadline` (epoch seconds)."""
        p = subprocess.Popen([self.exe, "--auth", self.auth, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1, env=self.env)
        killer = threading.Timer(max(1.0, deadline - time.time()), p.kill)
        killer.start()
        tail: list[str] = []
        try:
            for line in p.stdout:
                line = clean(line.rstrip())
                print(line, flush=True)
                tail = (tail + [line])[-80:]
                if on_line:
                    on_line(line)
            code = p.wait()
        finally:
            killer.cancel()
        return code, "\n".join(tail)

    def usage(self) -> tuple[float | None, float | None]:
        """(balance in units, account-wide burn rate in units/h); None where unreadable."""
        code, out = self.run(["usage"], timeout=120)
        b = re.search(r"Current balance:\s*([\d.]+)", out)
        r = re.search(r"Usage rate:\s*([\d.]+)", out)
        return (float(b.group(1)) if code == 0 and b else None, float(r.group(1)) if code == 0 and r else None)

    def assignments(self) -> list[dict] | None:
        """Every VM on the account, from Colab's side; None if they could not be listed."""
        try:
            r = subprocess.run([sys.executable, "-c", self._PY, "list"], capture_output=True, text=True, timeout=120,
                               env=self.env, check=False)
            return json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 and r.stdout.strip() else None
        except (subprocess.TimeoutExpired, ValueError, IndexError):
            return None

    def unassign(self, endpoint: str) -> bool:
        try:
            r = subprocess.run([sys.executable, "-c", self._PY, "unassign", endpoint], capture_output=True, text=True,
                               timeout=120, env=self.env, check=False)
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def _gpu_vms(found: list[dict] | None) -> list[dict]:
    return [a for a in (found or []) if str(a.get("accelerator", "")).upper() not in ("", "NONE", "CPU")]


@dataclass
class ColabOutcome:
    state: str                       # complete | error | refused | no_gpu | lost
    message: str = ""
    gpu: str | None = None
    units_used: float | None = None
    status: dict = field(default_factory=dict)
    results: Path | None = None
    log: list[str] = field(default_factory=list)


class ColabRunner:
    def __init__(self, cli: ColabCLI, gpus: tuple[str, ...] = ("T4", "L4"), min_balance: float = 20.0,
                 request_timeout_s: float = 900, setup_minutes: float = 15, clock=time.time, log=print,
                 busy_waits: tuple[float, ...] = (60, 120, 240), sleep=time.sleep):
        """busy_waits: pauses before re-asking for the same GPU when Colab's allocator answers with a transient server
        error (HTTP 5xx, "Bad Gateway"): on 16 Dec an L4 request failed once with HTTP 502 and the whole launch gave up."""
        self.busy_waits, self.sleep = tuple(busy_waits), sleep
        self.cli, self.gpus, self.min_balance = cli, tuple(gpus), float(min_balance)
        self.request_timeout_s, self.setup_minutes, self.clock, self.log = request_timeout_s, setup_minutes, clock, log

    def ready(self, max_units: float) -> tuple[bool, str]:
        """Signed in, enough units, and no other GPU VM on the account. Free to ask."""
        balance, _rate = self.cli.usage()
        if balance is None:
            return False, "Colab sign-in or usage check failed (secret COLAB_ADC_JSON)"
        if balance < self.min_balance + max_units:
            return False, (f"balance {balance:.1f} units is below the floor kept for other work ({self.min_balance:.0f}) "
                           f"plus this run's cap ({max_units:g})")
        found = self.cli.assignments()
        if found is None:
            return False, "could not list the account's Colab VMs, so it is not safe to start one"
        busy = _gpu_vms(found)
        if busy:
            kinds = ", ".join(sorted({str(a.get('accelerator')) for a in busy}))
            return False, (f"another GPU VM is up on the account ({kinds}); Mochizuki's runner would stop this "
                           f"run's VM, so not starting")
        return True, f"balance {balance:.1f} units"

    def run(self, session: str, make_script, max_units: float, job_deadline: float, workdir: Path) -> ColabOutcome:
        """Open one VM (the first GPU granted, cheapest first), run the job, fetch results, always stop it.
        `make_script(deadline)` renders the job for the deadline this VM gets (epoch seconds)."""
        notes: list[str] = []
        balance_before, _ = self.cli.usage()
        before = {a["endpoint"] for a in (self.cli.assignments() or [])}
        gpu = None
        for g in self.gpus:
            for attempt in range(len(self.busy_waits) + 1):
                code, out = self.cli.run(["new", "-s", session, "--gpu", g], timeout=self.request_timeout_s)
                if code == 0:
                    gpu = g
                    break
                out = clean(out).strip()
                notes.append(f"{g}: {(out.splitlines()[-1] if out else f'exit {code}')[:200]}")
                self._stop_late(before, g, notes)
                transient = any(m in out for m in ("HTTP 50", "Bad Gateway", "Service Unavailable", "Gateway Timeout"))
                if not transient or attempt == len(self.busy_waits):
                    break
                self.log(f"[colab] {g}: transient allocator error, asking again in {self.busy_waits[attempt]:.0f} s")
                self.sleep(self.busy_waits[attempt])
            if gpu is not None:
                break
        if gpu is None:
            return ColabOutcome("no_gpu", "no GPU granted: " + "; ".join(notes), log=notes)
        mine = {a["endpoint"] for a in (self.cli.assignments() or [])
                if a["endpoint"] not in before and str(a.get("accelerator", "")).upper() == gpu.upper()}
        rate = RATES.get(gpu, 6.0)
        deadline = min(job_deadline, self.clock() + max_units / rate * 3600)
        self.log(f"colab: session {session} on {gpu} at ~{rate} units/h; at most "
                 f"{(deadline - self.clock()) / 60:.0f} min (cap {max_units:g} units)")
        out_tgz = workdir / "colab-results.tar.gz"
        outcome = ColabOutcome("lost", gpu=gpu, log=notes)
        try:
            job = workdir / "medha_job.py"
            job.write_text(make_script(deadline))
            code, tail = self.cli.stream(["exec", "-s", session, "-f", str(job), "--timeout", "0"], deadline + 60)
            markers = [m for m in ("MEDHA-NO-GPU", "MEDHA-FAILED", "MEDHA-DONE") if m in tail]
            got = self._download(session, out_tgz)
            outcome.status = _status_of(out_tgz) if got else {}
            outcome.results = out_tgz if got else None
            if "MEDHA-NO-GPU" in markers:
                outcome.state = "no_gpu"
            elif markers and outcome.status.get("ok"):
                outcome.state = "complete"
            elif markers:
                outcome.state = "error"
            else:
                notes.append(f"the job did not finish (exit {code}); kept the steps packed before: {tail[-300:]}")
            outcome.message = outcome.status.get("error", "") or "; ".join(notes)
            return outcome
        finally:
            code, out = self.cli.run(["stop", "-s", session], timeout=300)
            if code != 0:
                notes.append(f"stop said: {out.strip()[-200:]}")
            still = {a["endpoint"] for a in (self.cli.assignments() or [])} & mine
            for ep in still:                  # this run's VM and still up: stop it directly
                notes.append(("stopped" if self.cli.unassign(ep) else "COULD NOT STOP") + " this run's VM directly")
            balance_after, _ = self.cli.usage()
            if balance_before is not None and balance_after is not None:
                outcome.units_used = round(balance_before - balance_after, 2)
            self.log(f"colab: session {session} stopped" + (f"; {'; '.join(notes)}" if notes else ""))

    def _stop_late(self, before: set, gpu: str, notes: list[str]) -> None:
        """After a refused request, a VM can still come up for it. Stop it only if it is certainly ours: a new
        endpoint with exactly the GPU this request asked for."""
        found = self.cli.assignments()
        for a in found or []:
            if a["endpoint"] not in before and str(a.get("accelerator", "")).upper() == gpu.upper():
                ok = self.cli.unassign(a["endpoint"])
                notes.append(f"{'stopped' if ok else 'COULD NOT STOP'} a late {gpu} VM from this run's request")

    def _download(self, session: str, dest: Path, tries: int = 2) -> bool:
        for _ in range(tries):
            code, _ = self.cli.run(["download", "-s", session, f"{REMOTE_OUT}/results.tar.gz", str(dest)], timeout=1800)
            if code == 0 and dest.exists():
                return True
        return False


def _status_of(tgz: Path) -> dict:
    import tarfile

    try:
        with tarfile.open(tgz) as t:
            f = t.extractfile("status.json")
            return json.loads(f.read()) if f else {}
    except (tarfile.TarError, KeyError, ValueError, OSError):
        return {}


__all__ = ["RATES", "REMOTE_OUT", "ColabCLI", "ColabOutcome", "ColabRunner", "clean"]
