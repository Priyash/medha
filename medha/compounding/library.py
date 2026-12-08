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
