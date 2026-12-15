"""Judging models on a fixed task set: pass@k overall, by depth and task by task, and a name for the task set.

    task_fingerprint   names an evaluation set, so a score measured once is reused only on exactly the same tasks
    pass_at_k          share of tasks solved within k samples (no library), per depth, and each task's outcome
    judge              every model on the same tasks, one at a time
"""

from __future__ import annotations

import hashlib

from .library import Library


def task_fingerprint(tasks) -> str:
    """Names an evaluation set, so a base score measured once is reused only on exactly the same tasks."""
    h = hashlib.sha256()
    for t in tasks:
        h.update(repr((t.depth, t.examples, t.tests)).encode())
    return h.hexdigest()[:16]


def pass_at_k(solver, tasks, k: int) -> dict:
    """Share of tasks solved within k samples, per depth and overall (no library), and each task's outcome in
    order (`solved`), so two students judged on the same tasks can be compared task by task."""
    by_depth: dict[int, list[int]] = {}
    solved = []
    for t, at in zip(tasks, solver.attempt_many(tasks, Library(), samples=k)):
        by_depth.setdefault(t.depth, []).append(int(at.solved))
        solved.append(int(at.solved))
    per = {d: sum(v) / len(v) for d, v in sorted(by_depth.items())}
    return {"by_depth": per, "overall": sum(solved) / max(1, len(solved)), "solved": solved}


def model_reach(by_depth: dict, bar: float = 0.5) -> int:
    """The deepest depth up to which every depth is solved at pass@k >= bar (0: not even depth 1)."""
    reach = 0
    for d in sorted(int(x) for x in by_depth):
        if by_depth.get(d, by_depth.get(str(d), 0.0)) < bar:
            break
        reach = d
    return reach


def judge(models, tasks, k: int) -> dict:
    """Every model on the same tasks. `models`: (name, make_solver) pairs, made one at a time, so a GPU holds
    one adapter at a time. Returns each model's pass@k (overall, by depth, task by task) and its reach."""
    out = {}
    for name, make in models:
        r = pass_at_k(make(), tasks, k)
        r["reach"] = model_reach(r["by_depth"])
        out[name] = r
    return out


__all__ = ["task_fingerprint", "pass_at_k", "model_reach", "judge"]
