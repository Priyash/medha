"""Running model-written code safely: the ground-truth verifier for CAC.

Two layers:
  1. a static check: the code must parse, define `solve`, and use only a small allow-list of
     names (no imports, no attribute access to dunders, no open/exec/eval/os/sys/socket ...),
  2. execution in a separate, isolated Python process (`python -I`, empty environment, temporary
     working directory) with CPU-time, memory and wall-clock limits, killed on timeout.
The verifier is part of the sealed evaluator: the loop can never modify it.

The second layer is the security boundary; the first only keeps code inside it. A verifier that rejects
correct code is a ceiling of its own: until 9 Dec this one rejected lambda, xs.sort(), xs.reverse(),
seen.add(x), print and dict.fromkeys, so even the task generator's reference solution of every task
containing `dedupe` failed, and Qwen3-4B solved 1 of 519 tasks in the 8 Dec run (the symbolic search
solved the rest). The allow-lists now admit the ordinary list, dict and set methods and the builtins
that correct list code uses; tests/test_verifier.py checks every reference solution and the escapes.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass

ALLOWED_CALLS = {"len", "range", "sum", "min", "max", "sorted", "list", "dict", "set", "tuple", "abs",
                 "enumerate", "zip", "reversed", "any", "all", "map", "filter", "int", "bool",
                 # 9 Dec: common in correct model-written code; none reaches files, the network or internals
                 "print", "isinstance", "str", "float", "round", "divmod", "pow", "frozenset", "next", "iter",
                 "chr", "ord", "slice",
                 # so that `except ValueError:` and `raise ValueError(...)` work
                 "Exception", "ValueError", "IndexError", "KeyError", "TypeError", "ZeroDivisionError",
                 "StopIteration", "ArithmeticError"}
# attribute (method) names any object may use: the list, dict and set methods. Names starting with "_" are
# never allowed, and neither is str.format (format strings can reach attributes: "{0.__class__}").
ALLOWED_ATTRIBUTES = {
    "append", "extend", "insert", "pop", "index", "count", "copy", "sort", "reverse", "remove", "clear",
    "keys", "values", "items", "get", "setdefault", "update", "fromkeys",
    "add", "discard", "union", "intersection", "difference", "symmetric_difference", "issubset", "issuperset",
    "isdisjoint"}
FORBIDDEN = {"import", "open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars",
             "getattr", "setattr", "delattr", "input", "breakpoint", "help", "exit", "quit"}
FORBIDDEN_NODES = (ast.Import, ast.ImportFrom, ast.Global, ast.With, ast.AsyncWith, ast.AsyncFor,
                   ast.AsyncFunctionDef, ast.Await, ast.ClassDef)

MAX_SOURCE_CHARS = 20_000
MAX_OUTPUT_CHARS = 1_000_000

_RUNNER = r"""
import json, sys
sys.setrecursionlimit(200)
src, cases = json.loads(sys.stdin.read())
ns = {"__builtins__": {n: __builtins__[n] if isinstance(__builtins__, dict) else getattr(__builtins__, n)
                       for n in %s}}
ns["__builtins__"]["print"] = lambda *a, **k: None   # model code may print; only the result line counts
exec(src, ns)
out = []
for xs in cases:
    try:
        out.append(ns["solve"](list(xs)))
    except Exception as e:
        out.append({"error": type(e).__name__})
print(json.dumps(out))
""" % sorted(ALLOWED_CALLS)


@dataclass
class Verdict:
    ok: bool
    passed: int
    total: int
    reason: str = ""


def static_check(src: str, library_names=()) -> str:
    """'' if the code is acceptable, otherwise the reason it is rejected."""
    if len(src) > MAX_SOURCE_CHARS:
        return "source too long"
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return f"syntax error: {e.msg}"
    names = set(ALLOWED_CALLS) | set(library_names)
    defined = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    if "solve" not in defined:
        return "no solve() defined"
    # names the code binds itself (assignments, parameters, loop and comprehension targets): calling one is
    # calling something this code defined, e.g. `f = lambda x: x + 1` or a function passed as an argument
    bound = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    bound |= {a.arg for n in ast.walk(tree) if isinstance(n, ast.arguments)
              for a in n.posonlyargs + n.args + n.kwonlyargs + [x for x in (n.vararg, n.kwarg) if x]}
    for node in ast.walk(tree):
        if isinstance(node, FORBIDDEN_NODES):
            return f"forbidden construct: {type(node).__name__}"
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr not in ALLOWED_ATTRIBUTES):
            return f"forbidden attribute: {node.attr}"
        if isinstance(node, ast.Name) and (node.id in FORBIDDEN or node.id.startswith("__")):
            return f"forbidden name: {node.id}"
        if isinstance(node, ast.arg) and node.arg.startswith("__"):
            return f"forbidden name: {node.arg}"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id not in names and node.func.id not in defined and node.func.id not in bound:
                return f"call to unknown function: {node.func.id}"
    return ""


def _limits():  # applied in the child before exec (POSIX only)
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))       # cannot write files
    except (ImportError, ValueError, OSError):
        pass
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20))  # not supported on macOS
    except (ImportError, ValueError, OSError):
        pass


class Executor:
    def __init__(self, timeout: float = 5.0):
        self.timeout = timeout

    def run(self, src: str, inputs) -> list | None:
        with tempfile.TemporaryDirectory() as tmp:
            try:
                proc = subprocess.run([sys.executable, "-I", "-c", _RUNNER], input=json.dumps([src, inputs]),
                                      capture_output=True, text=True, timeout=self.timeout, cwd=tmp, env={},
                                      preexec_fn=_limits if os.name == "posix" else None)
            except subprocess.TimeoutExpired:
                return None
        if proc.returncode != 0 or len(proc.stdout) > MAX_OUTPUT_CHARS:
            return None
        try:
            return json.loads(proc.stdout.strip().splitlines()[-1])
        except (json.JSONDecodeError, IndexError):
            return None

    def verify(self, src: str, cases, library_src: str = "", library_names=()) -> Verdict:
        reason = static_check(library_src + "\n" + src, library_names)
        if reason:
            return Verdict(False, 0, len(cases), reason)
        outs = self.run(library_src + "\n" + src, [xs for xs, _ in cases])
        if outs is None:
            return Verdict(False, 0, len(cases), "crashed or timed out")
        passed = sum(o == y for o, (_, y) in zip(outs, cases))
        return Verdict(passed == len(cases), passed, len(cases))
