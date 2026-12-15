"""The verifier's reward for one answer, and GRPO groups of answers scored with it.

    graded_reward   1.0 if solve() passes every example and hidden test, else the share of hidden tests it passes
    rollout         G answers per task from a solver's backend, each with its graded reward
"""

from __future__ import annotations

from ..core.sandbox import Executor, static_check
from .dsl import Task
from .library import Library, solution_source


def graded_reward(executor: Executor, task: Task, text: str, library_src: str = "", names=()) -> float:
    """A completion's reward: 1.0 if its solve() gets every example and hidden test right; otherwise the share of the
    HIDDEN tests it gets right (0 if it does not parse or fails the static check). Graded, so a near miss teaches the
    policy something, but the shown examples earn nothing on their own: a solve() that hard-codes them (the shortcut RL
    finds first) passes no hidden test and scores 0. One sandbox run per completion."""
    program = solution_source(text)
    if program is None or static_check(library_src + "\n" + program, names):
        return 0.0
    examples, tests = list(task.examples), list(task.tests)
    outs = executor.run(library_src + "\n" + program, [list(x) for x, _ in examples + tests])
    if outs is None or len(outs) != len(examples) + len(tests):
        return 0.0
    ok = [o == list(y) for o, (_, y) in zip(outs, examples + tests)]
    if all(ok):
        return 1.0
    hidden = ok[len(examples):]
    return sum(hidden) / len(hidden) if hidden else 0.0


def rollout(solver, tasks, g: int) -> list[tuple[str, list[str], list[float]]]:
    """G answers per task from the solver's backend (the current policy), no library, each with its graded reward."""
    empty = Library()
    src, names = solver.library_source(empty)
    prompts = [solver.prompt(t, empty) for t in tasks]
    batches = solver.backend.generate_batch(prompts, g, solver.max_tokens, solver.temperature)
    seen = getattr(solver.backend, "_text", None)     # the text the policy read (its chat template applied)
    return [(seen(p) if seen else p, [c.text for c in comps],
             [graded_reward(solver.executor, t, c.text, src, names) for c in comps])
            for p, t, comps in zip(prompts, tasks, batches)]


__all__ = ["graded_reward", "rollout"]
