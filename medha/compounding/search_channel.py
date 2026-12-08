"""The symbolic search channel: the two leads that survived their compute-matched controls, in the real loop.

Before the LLM is sampled, Medha searches over its certified vocabulary (DSL primitives + library helpers
that compute a known step chunk) with the self-distilled policy (`BigramPolicy`, refit on certified
programs) under a hard budget, to a depth beyond what the deployed solver reaches (the amplification
margin). A hit is turned into a `solve` function and verified by the sandboxed executor like any LLM answer;
it costs symbol evaluations, not tokens (both are logged so the arms stay comparable).
"""

from __future__ import annotations

from .abduction import Symbol
from .depth import run_fast
from .dsl import PRIMITIVES, Step
from .policy_search import BigramPolicy, GuidedSearch


def step_symbols() -> list[Symbol]:
    out = []
    for op, (ks, _) in sorted(PRIMITIVES.items()):
        for k in ks:
            st = Step(op, k)
            out.append(Symbol(str(st), (str(st),), (lambda s: (lambda xs: run_fast((s,), xs)))(st)))
    return out


class SearchChannel:
    def __init__(self, depth: int = 4, budget: int = 600, window: int = 30):
        """window: the policy is refit on only the last `window` certified programs (tracking, CAC-R C3):
        a short window held the frontier ~7 generations longer and roughly halved the compute growth needed
        to keep it flat (research_notes/Unbounded.md). 0 = every certified program. With a symbolic library
        a short window is harmful: refit only on recent deep, macro-built programs, the policy put nearly all
        its mass on long macros and solved 0 of 24 fresh depth 2-5 tasks at budget 600 (15-16 of 24 when
        refit on all history; CPU replay, 9 Dec)."""
        self.depth, self.budget, self.window = depth, budget, window
        self.base = step_symbols()
        self.steps = {s.name: s for s in self.base}
        self.policy = BigramPolicy()
        self.certified: list[tuple] = []
        self.evals = 0
        self.macros: dict[str, Symbol] = {}

    @staticmethod
    def make_symbol(name: str, chunk) -> Symbol:
        steps = tuple(_step(s) if isinstance(s, str) else s for s in chunk)
        return Symbol(name, tuple(str(s) for s in steps), (lambda c: (lambda xs: run_fast(c, xs)))(steps))

    def add_macro(self, name: str, chunk) -> None:
        """A library helper whose behaviour equals a step chunk (Steps or step names, any length)."""
        if chunk and name not in self.macros:
            self.macros[name] = self.make_symbol(name, chunk)

    def remove_macro(self, name: str) -> None:
        self.macros.pop(name, None)

    def refit(self) -> None:
        self.policy.fit(self.certified[-self.window:] if self.window else self.certified)

    def symbols(self) -> list[Symbol]:
        return self.base + list(self.macros.values())

    def solve(self, task, budget: int | None = None) -> tuple | None:
        s = GuidedSearch(self.depth, budget or self.budget, self.policy)
        p = s.solve(task.examples, self.symbols())
        self.evals += s.evals
        return p

    def steps_of(self, program: tuple, extra: dict | None = None) -> list[Step]:
        """Primitive steps of a program; `extra`: symbols not (yet) in the library, e.g. a candidate on trial."""
        macros = {**self.macros, **(extra or {})}
        out = []
        for name in program:
            out.extend(_step(st) for st in (macros[name].body if name in macros else (name,)))
        return out

    def verifies(self, program: tuple, task, extra: dict | None = None) -> bool:
        """The program on the task's examples and hidden tests, run directly (it is a DSL step sequence, not
        model-written code, so it needs no sandbox; the loop still certifies every hit with the executor)."""
        steps = self.steps_of(program, extra)
        return all(run_fast(steps, xs) == ys for xs, ys in task.examples + task.tests)

    def used(self, program: tuple) -> tuple[str, ...]:
        """The macros (library helpers) a program calls: the reuse audit used to record none for search hits."""
        return tuple(dict.fromkeys(n for n in program if n in self.macros))

    def code(self, program: tuple) -> str:
        """A `solve` that inlines each symbol's steps (no library needed at run time)."""
        lines = ["def solve(xs):"]
        for name in program:
            body = self.macros[name].body if name in self.macros else (name,)
            for st in body:
                lines.append(f"    xs = {_code(st)}")
        lines.append("    return xs")
        return "\n".join(lines) + "\n"

    def record(self, program: tuple) -> None:
        self.certified.append(tuple(program))


def _step(step_name: str) -> Step:
    op, _, rest = step_name.partition("(")
    return Step(op, int(rest[:-1]) if rest else None)


def _code(step_name: str) -> str:
    return _step(step_name).code()
