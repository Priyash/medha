"""The growing library of abstractions, with provenance and exact removal.

Every entry is an executable helper `name(xs) -> xs` that passed the admission test. The library is
part of the solver's prompt, so its size is a real cost: the endpoint counts prompt tokens too.
Removal is exact (an entry and everything admitted on top of it can be revoked from the ledger).
"""

from __future__ import annotations

import ast
import copy
from dataclasses import dataclass, field


@dataclass
class Entry:
    name: str
    code: str
    cycle: int
    evidence: dict = field(default_factory=dict)   # what the admission test measured
    uses: int = 0


class Library:
    def __init__(self, max_entries: int = 64):
        self.entries: dict[str, Entry] = {}
        self.max_entries = max_entries
        self.ledger: list[tuple[str, str, int]] = []   # (action, name, cycle)

    def __len__(self):
        return len(self.entries)

    @property
    def names(self) -> list[str]:
        return list(self.entries)

    def source(self) -> str:
        return "\n".join(e.code for e in self.entries.values())

    def render(self) -> str:
        if not self.entries:
            return "(empty)"
        return "\n".join(e.code.strip() for e in self.entries.values())

    def add(self, entry: Entry) -> None:
        self.entries[entry.name] = entry
        self.ledger.append(("add", entry.name, entry.cycle))
        if len(self.entries) > self.max_entries:  # prune the least used, oldest first
            victim = min(self.entries.values(), key=lambda e: (e.uses, e.cycle))
            self.remove(victim.name, entry.cycle)

    def remove(self, name: str, cycle: int) -> None:
        if self.entries.pop(name, None) is not None:
            self.ledger.append(("remove", name, cycle))

    def count_uses(self, src: str) -> list[str]:
        """Which library helpers a solution calls; increments their use counts."""
        try:
            called = {n.func.id for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call)
                      and isinstance(n.func, ast.Name)}
        except SyntaxError:
            return []
        used = [n for n in self.entries if n in called]
        for n in used:
            self.entries[n].uses += 1
        return used


def bundle_dependencies(functions: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Make each proposed helper self-contained. A helper that calls a sibling from the same proposal gets that
    sibling, and the siblings it calls in turn, nested at the top of its body. Without this every composite a
    miner builds on its own small helpers is rejected as "call to unknown function": on Qwen3-4B (8 Dec) the
    only multi-step candidates, square_cumulative_sum_list and square_prefix_sums, died that way while their
    one-primitive parts were rightly rejected as aliases."""
    trees = {}
    for name, src in functions:
        try:
            node = ast.parse(src).body[0]
        except (SyntaxError, IndexError):
            continue
        if isinstance(node, ast.FunctionDef):
            trees[name] = node

    def calls(name: str) -> set[str]:
        return {c.func.id for c in ast.walk(trees[name]) if isinstance(c, ast.Call)
                and isinstance(c.func, ast.Name) and c.func.id in trees and c.func.id != name}

    out = []
    for name, src in functions:
        if name not in trees:
            out.append((name, src))
            continue
        need, stack = [], sorted(calls(name))
        while stack:
            dep = stack.pop()
            if dep == name or dep in need:
                continue
            need.append(dep)
            stack.extend(sorted(calls(dep)))
        if not need:
            out.append((name, src))
            continue
        fn = copy.deepcopy(trees[name])
        fn.body = [copy.deepcopy(trees[d]) for d in sorted(need)] + fn.body
        out.append((name, ast.unparse(fn) + "\n"))
    return out


def strip_reasoning(text: str) -> str:
    """The answer part of a reasoning model's completion: what follows the last </think>. Drafts written while
    reasoning never count, and a completion whose reasoning was cut off (max_tokens) has no answer at all."""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1]
    if "<think>" in text:
        return ""
    return text


def _drop_language_tag(block: str) -> str:
    """A fenced block without its language tag. Qwen3-8B (8 Dec) once ended a completion with an opening fence
    and its tag and nothing else ("```python"): the old split assumed a newline and crashed a 4-hour run."""
    head, _, rest = block.partition("\n")
    return rest if head.strip().lower() in ("python", "py", "python3") else block


_TYPING_MODULES = ("typing", "__future__", "collections.abc")


def _without_annotations(node):
    """Type hints are dropped: they need `from typing import ...` (an import, which the sandbox refuses) and
    are evaluated when the function is defined, so keeping the hints but not the import would crash."""
    for n in ast.walk(node):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            n.returns = None
        if isinstance(n, ast.arg):
            n.annotation = None
    return node


def solution_source(text: str) -> str | None:
    """The program a completion answers with, or None if it defines no `solve(xs)`.

    Until 10 Dec only the lines of `solve` itself were verified: a correct answer that defined a helper function
    beside it ("call to unknown function: double_evens") or imported `typing` for its hints was a failure.
    Now: every fenced block of the ANSWER part (after the last </think>, so drafts written while reasoning never
    count), in order, keeping the top-level function definitions and assignments. Later definitions replace
    earlier ones, so the last `solve` written is the one judged. Example calls, prints and asserts at the top level
    are dropped (they are not the answer, and could fail on their own); `typing` / `__future__` imports and type
    hints are dropped; any other import is kept, so the sandbox still refuses it."""
    answer = strip_reasoning(text)
    blocks = [_drop_language_tag(b) for b in answer.split("```")[1::2]] or [answer]
    kept: list = []
    for b in blocks:
        try:
            tree = ast.parse(b)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            continue
        for node in tree.body:
            if isinstance(node, (ast.ImportFrom, ast.Import)):
                mods = [node.module or ""] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
                if all(m.split(".")[0] in ("typing", "__future__") or m in _TYPING_MODULES for m in mods):
                    continue
                kept.append(node)
            elif isinstance(node, (ast.FunctionDef, ast.Assign)):
                kept.append(_without_annotations(node))
            elif isinstance(node, ast.AnnAssign) and node.value is not None and isinstance(node.target, ast.Name):
                kept.append(ast.Assign(targets=[node.target], value=node.value, lineno=node.lineno))
    if not any(isinstance(n, ast.FunctionDef) and n.name == "solve" and len(n.args.args) == 1 for n in kept):
        return None
    module = ast.fix_missing_locations(ast.Module(body=kept, type_ignores=[]))
    try:
        return ast.unparse(module) + "\n"
    except (ValueError, RecursionError):
        return None


def reasoning_state(text: str) -> str:
    """'closed' (reasoning ended with </think>), 'cut_off' (<think> with no </think>: max_tokens hit first),
    or 'no_tags' (no reasoning markup at all; in thinking mode that would mean the tags were stripped)."""
    if "</think>" in text:
        return "closed"
    return "cut_off" if "<think>" in text else "no_tags"


def parse_functions(text: str) -> list[tuple[str, str]]:
    """(name, source) of every single-argument top-level function in fenced or plain code, in the answer part
    of the completion (strip_reasoning)."""
    text = strip_reasoning(text)
    blocks = [_drop_language_tag(b) for b in text.split("```")[1::2]] or [text]
    out = []
    for b in blocks:
        try:
            tree = ast.parse(b)
        except (SyntaxError, ValueError, RecursionError, MemoryError):   # malformed output is just not code
            continue
        lines = b.splitlines()
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and len(node.args.args) == 1:
                out.append((node.name, "\n".join(lines[node.lineno - 1:node.end_lineno]) + "\n"))
    return out
