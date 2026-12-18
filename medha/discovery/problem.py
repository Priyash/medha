"""What a discovery problem is: an exact scorer, the record to beat, and how a search program talks to it.

Every problem is one subclass with five pieces:

    key, title, direction       "6.2", a name, "min" or "max" (which way is better)
    prior_best, best_known      the record before AlphaEvolve and the current record, with their source
    describe()                  the statement a prompt shows the model (definition, construction format, scale)
    hints                       expert advice taken from the source's text (a run reports whether it used them)
    baseline()                  a valid, simple construction every search may start from
    evaluate(construction)      the exact score, or why the construction is invalid

A search program (AlphaEvolve's "search mode") defines

    def search(best, budget_s, seed):   # best: the best construction so far; returns a construction

and runs in medha.core.runner within budget_s. Its construction is scored here, by the problem, in the caller's process:
a program can never report its own score.

Optional hooks, for a problem whose programs are a FIXED frame around an editable block (problems/no_five_sphere_policy.py:
a fixed search engine plus a model-written policy). The loop and the prompt use each only when the problem defines it;
no other problem changes:

    program_view(code) -> str                  the editable block: what prompts show and the novelty filter compares
    program_from_view(view, parent_code) -> str   an edited block spliced back into the frame (a whole program)
    editable_entry: str                        the function an edited block must define (instead of search)
    answer_instruction(budget_s, diff) -> str  the prompt's closing instruction
    check_program(code) -> str | None          a reason to refuse the program before evaluation (e.g. the frame changed)
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

SEARCH_ENTRY = "search"


@dataclass(frozen=True)
class Score:
    valid: bool
    value: float = math.nan       # the objective (lower is better for "min", higher for "max")
    reason: str = ""              # why it is invalid
    detail: dict = field(default_factory=dict)   # secondary metrics (size, symmetry...), for diversity and reports

    @staticmethod
    def invalid(reason: str) -> "Score":
        return Score(False, math.nan, reason)


class Problem(ABC):
    key: str
    title: str
    direction: str                # "min" | "max"
    prior_best: float             # the record before AlphaEvolve
    best_known: float             # the current record
    source: str                   # where both numbers come from
    hints: tuple[str, ...] = ()   # expert advice from the source's own text; prompts include it only when asked to

    @abstractmethod
    def describe(self) -> str: ...

    @abstractmethod
    def baseline(self): ...

    @abstractmethod
    def evaluate(self, construction) -> Score: ...

    def seed_program(self) -> str | None:
        """The text of a strong starting search program, if this problem has one (medha/discovery/seeds/)."""
        return None

    # -------------------------------------------------------------- shared by every problem
    def better(self, a: float, b: float) -> bool:
        """a strictly better than b (nan is never better)."""
        if math.isnan(a):
            return False
        if math.isnan(b):
            return True
        return a < b if self.direction == "min" else a > b

    def beats(self, value: float, record: float | None = None) -> bool:
        return self.better(value, self.best_known if record is None else record)

    def fitness(self, score: Score) -> float:
        """Higher is better for every problem (selection code never needs to know the direction); -inf if invalid."""
        if not score.valid:
            return -math.inf
        return -score.value if self.direction == "min" else score.value

    def prompt_block(self, hints: bool = False) -> str:
        """The problem as a prompt shows it, with the records to beat (and the expert hints, if asked)."""
        goal = "as small as possible" if self.direction == "min" else "as large as possible"
        advice = "".join(f"\nHint: {h}" for h in self.hints) if hints else ""
        return (f"Problem {self.key}: {self.title}\n{self.describe().strip()}{advice}\n\n"
                f"The score must be {goal}. Record before AlphaEvolve: {self.prior_best}; current record: "
                f"{self.best_known}.\nWrite a Python function `{SEARCH_ENTRY}(best, budget_s, seed)` that starts from "
                f"`best` (the best construction found so far), searches for at most `budget_s` seconds, and returns a "
                f"construction in the same format. You may import numpy, math, random, itertools, functools, "
                f"collections, heapq.")


__all__ = ["Problem", "Score", "SEARCH_ENTRY"]
