"""The symbolic search channel: the two leads that survived their compute-matched controls, in the real loop.

Before the LLM is sampled, Medha searches over its certified vocabulary (DSL primitives + library helpers
that compute a known step chunk) with the self-distilled policy (`BigramPolicy`, refit on certified
programs) under a hard budget, to a depth beyond what the deployed solver reaches (the amplification
margin). A hit is turned into a `solve` function and verified by the sandboxed executor like any LLM answer;
it costs symbol evaluations, not tokens (both are logged so the arms stay comparable).
"""

from __future__ import annotations

from .abduction import Symbol
from .dsl import PRIMITIVES, Step, run_steps
from .policy_search import BigramPolicy, GuidedSearch


def step_symbols() -> list[Symbol]:
    out = []
    for op, (ks, _) in sorted(PRIMITIVES.items()):
        for k in ks:
            st = Step(op, k)
            out.append(Symbol(str(st), (str(st),), (lambda s: (lambda xs: run_steps((s,), xs)))(st)))
    return out


class SearchChannel:
    def __init__(self, depth: int = 4, budget: int = 600, window: int = 30):
        """window: the policy is refit on only the last `window` certified programs (tracking, CAC-R C3):
        a short window held the frontier ~7 generations longer and roughly halved the compute growth needed
        to keep it flat (research_notes/Unbounded.md)."""
        self.depth, self.budget, self.window = depth, budget, window
        self.base = step_symbols()
        self.steps = {s.name: s for s in self.base}
        self.policy = BigramPolicy()
        self.certified: list[tuple] = []
        self.evals = 0
        self.macros: dict[str, Symbol] = {}

    def add_macro(self, name: str, chunk) -> None:
        """A library helper whose behaviour equals a step chunk (BehaviouralFingerprint.chunk_of)."""
        if chunk and name not in self.macros:
            body = tuple(str(s) for s in chunk)
            self.macros[name] = Symbol(name, body, (lambda c: (lambda xs: run_steps(c, xs)))(tuple(chunk)))

    def refit(self) -> None:
        self.policy.fit(self.certified[-self.window:])

    def solve(self, task) -> tuple | None:
        s = GuidedSearch(self.depth, self.budget, self.policy)
        p = s.solve(task.examples, self.base + list(self.macros.values()))
        self.evals += s.evals
        return p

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


def _code(step_name: str) -> str:
    op, _, rest = step_name.partition("(")
    k = int(rest[:-1]) if rest else None
    return Step(op, k).code()
