"""Scoring a proposed program: a cascade of cheaper checks before the expensive run (AlphaEvolve, L408-413).

    check   it parses and defines search()                                  (no process started)
    smoke   it returns a valid construction within a short budget          (seconds)
    full    it runs for the full budget from the best construction so far   (the score that counts)

The construction a program returns is scored by the Problem, in this process. The program never reports its own score.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass

from ..core.runner import ProgramRunner
from .problem import SEARCH_ENTRY, Problem, Score


@dataclass(frozen=True)
class Evaluation:
    score: Score
    construction: object
    stage: str            # the last stage reached: "check" | "smoke" | "full"
    seconds: float


def defines_entry(code: str) -> str:
    """'' if the code parses and defines the entry function, else the reason it does not."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"SyntaxError: {e.msg} (line {e.lineno})"
    if not any(isinstance(n, ast.FunctionDef) and n.name == SEARCH_ENTRY for n in tree.body):
        return f"no top-level {SEARCH_ENTRY}() defined"
    return ""


class Evaluator:
    def __init__(self, problem: Problem, runner: ProgramRunner | None = None, budget_s: float = 10.0,
                 smoke_s: float = 2.0):
        self.problem, self.runner = problem, runner or ProgramRunner()
        self.budget_s, self.smoke_s = budget_s, smoke_s

    def __call__(self, code: str, best, seed: int) -> Evaluation:
        why = defines_entry(code)
        if why:
            return Evaluation(Score.invalid(why), None, "check", 0.0)
        smoke = self.runner.call(code, SEARCH_ENTRY, [best, self.smoke_s, seed], budget_s=self.smoke_s)
        spent = smoke.seconds
        if not smoke.ok:
            return Evaluation(Score.invalid(smoke.reason), None, "smoke", spent)
        first = self.problem.evaluate(smoke.value)
        if not first.valid:
            return Evaluation(first, None, "smoke", spent)
        full = self.runner.call(code, SEARCH_ENTRY, [best, self.budget_s, seed], budget_s=self.budget_s)
        spent += full.seconds
        if not full.ok:                       # the smoke result stands: the program works, just not for the full budget
            return Evaluation(first, smoke.value, "smoke", spent)
        score = self.problem.evaluate(full.value)
        if not score.valid or self.problem.fitness(first) > self.problem.fitness(score):
            return Evaluation(first, smoke.value, "full", spent)    # a longer run must not be scored worse than a short one
        return Evaluation(score, full.value, "full", spent)


__all__ = ["Evaluator", "Evaluation", "defines_entry"]
