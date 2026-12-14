"""External benchmarks: tasks Medha's own generator did not make, judged by the same verifier.

BIG-bench `list_functions` (Rule et al., "The child as hacker", 2020; Apache 2.0): 250 list-to-list functions written by
people, each given as input/output pairs. The input and output types are Medha's (lists of small integers), the functions
are not: many need operations no DSL primitive has (insertions at an index, conditionals on position, repeats), so the
symbolic search cannot solve them and only what the model has learnt can. It is the yardstick that is not ours
(research/FRONTIER_REVIEW.md section 4): a generation of expert iteration counts as better only if it beats its base here,
on tasks nothing in its corpus was generated from.

Data: `scripts/infra/fetch_list_functions.py` writes data/list_functions/<cNNN>.json (each the subtask's task.json). A task shows
`shown` pairs (fixed by a seed) and hides the rest as tests, like every Medha task.
"""

from __future__ import annotations

import ast
import json
import random
from pathlib import Path

from .dsl import Task


def _as_list(v) -> list[int] | None:
    if isinstance(v, list):
        return v
    if isinstance(v, str):
        try:
            x = ast.literal_eval(v.strip())
        except (ValueError, SyntaxError):
            return None
        return x if isinstance(x, list) and all(isinstance(i, int) for i in x) else None
    return None


def load_list_functions(root: str | Path) -> dict[str, list[tuple[list[int], list[int]]]]:
    """name -> input/output pairs, from BIG-bench task.json files (one per subtask; `examples` with `input` and `target`,
    the target possibly a list of acceptable strings). Pairs that do not parse as integer lists are skipped."""
    out: dict = {}
    for f in sorted(Path(root).glob("*.json")):
        d = json.loads(f.read_text())
        pairs = []
        for ex in d.get("examples", []):
            tgt = ex.get("target")
            tgt = tgt[0] if isinstance(tgt, list) and tgt and isinstance(tgt[0], str) else tgt
            x, y = _as_list(ex.get("input")), _as_list(tgt)
            if x is not None and y is not None:
                pairs.append((x, y))
        if pairs:
            out[f.stem] = pairs
    return out


def list_function_tasks(fns: dict, shown: int = 4, max_tests: int = 16, seed: int = 0) -> list[Task]:
    """One Task per function: `shown` pairs as examples, up to `max_tests` of the rest as hidden tests (a fixed shuffle per
    function, so every model is judged on the same split). A function with fewer than shown + 2 pairs is skipped."""
    tasks = []
    for name in sorted(fns):
        pairs = list(fns[name])
        if len(pairs) < shown + 2:
            continue
        random.Random(f"{seed}:{name}").shuffle(pairs)
        tasks.append(Task(name, (), pairs[:shown], pairs[shown:shown + max_tests], {"benchmark": "list_functions"}))
    return tasks


__all__ = ["load_list_functions", "list_function_tasks"]
