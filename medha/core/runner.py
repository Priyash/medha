"""Running a model-written program that may use numpy, under a time and memory budget, in a separate process.

The list-task verifier (sandbox.py) forbids imports altogether. A discovery program is different: it is a search heuristic
that needs numpy and a few standard modules and runs for seconds to minutes. This runner is its boundary:

  - the program runs in its own `python -I` process with an empty environment, in a temporary directory, killed at the
    wall-clock limit;
  - POSIX limits: CPU seconds, address space (Linux), no file writes;
  - imports made BY THE PROGRAM are checked against an allow-list (numpy, math, random, itertools...); the modules
    those import for themselves are not, so numpy works;
  - the program's result comes back as JSON and is scored by the caller, never by the program.

What it is not: a defence against a determined attacker (Python cannot be sandboxed from inside Python). The threat model
is accidents and reward hacking by model-written code. The hard boundary on a GPU job is the throwaway VM it runs in.

    runner = ProgramRunner(allowed=SCIENTIFIC)
    out = runner.call(src, "search", args=[best, 10.0, 0], budget_s=10.0)
    out.ok, out.value, out.reason, out.seconds
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass

# modules a discovery program may import itself
SCIENTIFIC = frozenset({"numpy", "math", "random", "itertools", "functools", "collections", "heapq", "bisect",
                        "statistics", "fractions", "time", "copy", "operator", "dataclasses", "typing", "array"})
MAX_SOURCE_CHARS = 60_000
MAX_OUTPUT_BYTES = 64 * 2**20
GRACE_S = 5.0          # wall-clock time beyond the budget for interpreter start-up, imports and the result's encoding

_CHILD = r"""
import builtins, json, sys
sys.setrecursionlimit(10_000)
spec = json.loads(sys.stdin.read())
allowed = set(spec["allowed"])
_real_import = builtins.__import__

def _guarded(name, globals=None, locals=None, fromlist=(), level=0):
    # only imports written in the candidate's own code are checked; numpy's internal imports pass through
    if (globals or {}).get("__name__") == "__candidate__":
        top = name.split(".")[0]
        if level != 0 or top not in allowed:
            raise ImportError(f"import of {name!r} is not allowed")
    return _real_import(name, globals, locals, fromlist, level)

builtins.__import__ = _guarded
for _name in ("open", "input", "breakpoint", "exit", "quit", "help"):
    setattr(builtins, _name, None)
ns = {"__name__": "__candidate__", "__builtins__": builtins}
try:
    exec(compile(spec["src"], "<candidate>", "exec"), ns)
    fn = ns.get(spec["entry"])
    if not callable(fn):
        raise NameError(f"no function {spec['entry']}() defined")
    value = fn(*spec["args"])
    try:
        import numpy as _np
        if isinstance(value, _np.ndarray):
            value = value.tolist()
    except ImportError:
        pass
    out = {"ok": True, "value": value}
except BaseException as e:   # the candidate's failure is a result, not a crash of the runner
    out = {"ok": False, "reason": f"{type(e).__name__}: {str(e)[:300]}"}
try:
    text = json.dumps(out, allow_nan=False)
except (TypeError, ValueError) as e:     # NaN, infinity or an object JSON cannot carry
    text = json.dumps({"ok": False, "reason": f"result is not JSON: {str(e)[:200]}"})
sys.stdout.write("\n" + text)
"""


@dataclass(frozen=True)
class RunResult:
    ok: bool
    value: object = None
    reason: str = ""
    seconds: float = 0.0


def _limits(cpu_s: float, memory_mb: int):
    def apply():
        try:
            import resource

            cpu = int(cpu_s) + 1
            resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
            resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
        except (ImportError, ValueError, OSError):
            pass
        try:
            import resource

            resource.setrlimit(resource.RLIMIT_AS, (memory_mb * 2**20, memory_mb * 2**20))   # not enforced on macOS
        except (ImportError, ValueError, OSError):
            pass
    return apply


class ProgramRunner:
    def __init__(self, allowed=SCIENTIFIC, memory_mb: int = 2048, threads: int = 1):
        """threads: BLAS/OpenMP threads the program may use (1: many programs can run side by side on few cores)."""
        self.allowed, self.memory_mb, self.threads = frozenset(allowed), memory_mb, threads

    def call(self, src: str, entry: str, args: list, budget_s: float) -> RunResult:
        """Run `entry(*args)` from `src` within `budget_s` seconds of wall-clock (plus start-up grace)."""
        if len(src) > MAX_SOURCE_CHARS:
            return RunResult(False, reason="source too long")
        try:
            compile(src, "<candidate>", "exec")
        except SyntaxError as e:
            return RunResult(False, reason=f"SyntaxError: {e.msg} (line {e.lineno})")
        spec = json.dumps({"src": src, "entry": entry, "args": args, "allowed": sorted(self.allowed)})
        env = {k: str(self.threads) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                proc = subprocess.run([sys.executable, "-I", "-c", _CHILD], input=spec, capture_output=True, text=True,
                                      timeout=budget_s + GRACE_S, cwd=tmp, env=env,
                                      preexec_fn=_limits(budget_s + GRACE_S, self.memory_mb) if os.name == "posix" else None)
            except subprocess.TimeoutExpired:
                return RunResult(False, reason="timed out", seconds=time.monotonic() - t0)
        seconds = time.monotonic() - t0
        if len(proc.stdout) > MAX_OUTPUT_BYTES:
            return RunResult(False, reason="output too large", seconds=seconds)
        lines = proc.stdout.rstrip().splitlines()
        try:
            out = json.loads(lines[-1]) if lines else None
        except json.JSONDecodeError:
            out = None
        if not isinstance(out, dict):
            why = "killed (CPU or memory limit)" if proc.returncode and proc.returncode < 0 else "no result"
            return RunResult(False, reason=f"{why}: {proc.stderr.strip()[-300:]}", seconds=seconds)
        return RunResult(bool(out.get("ok")), out.get("value"), out.get("reason", ""), seconds)


__all__ = ["ProgramRunner", "RunResult", "SCIENTIFIC"]
