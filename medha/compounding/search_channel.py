"""The symbolic search channel: the two leads that survived their compute-matched controls, in the real loop.

Before the LLM is sampled, Medha searches over its certified vocabulary (DSL primitives + library helpers
that compute a known step chunk) with the self-distilled policy (`BigramPolicy`, refit on certified
programs) under a hard budget, to a depth beyond what the deployed solver reaches (the amplification
margin). A hit is turned into a `solve` function and verified by the sandboxed executor like any LLM answer;
it costs symbol evaluations, not tokens (both are logged so the arms stay comparable).
"""

from __future__ import annotations

import random

from .abduction import Symbol
from .depth import run_bounded, run_fast
from .dsl import PRIMITIVES, Step
from .policy_search import BigramPolicy, GuidedSearch


PREFIX_SEP = "~"       # `macro~j`: the first j steps of a macro (conditioned.TopKSearch with prefix=True)
PARAM_SEP = "@"        # `tpl@i`: the i-th filled-in version of a template (a routine with parameters)


def base_name(name: str) -> str:
    """The symbol a program element stands for: a partial use `macro~j` is a use of `macro`, and a version `tpl@i` of a
    template is a use of `tpl`."""
    return name.partition(PREFIX_SEP)[0].partition(PARAM_SEP)[0]


def body_of(name: str, bodies: dict) -> tuple:
    """Primitive steps of a program element: a symbol's body, the first j steps of one (`macro~j`), or a primitive."""
    if name in bodies:
        return tuple(bodies[name])
    base, sep, j = name.rpartition(PREFIX_SEP)
    if sep and j.isdigit() and base in bodies:
        return tuple(bodies[base][:int(j)])
    return (name,)


def step_symbols() -> list[Symbol]:
    out = []
    for op, (ks, _) in sorted(PRIMITIVES.items()):
        for k in ks:
            st = Step(op, k)
            out.append(Symbol(str(st), (str(st),), (lambda s: (lambda xs: run_bounded((s,), xs)))(st)))
    return out


class SearchChannel:
    def __init__(self, depth: int = 4, budget: int = 600, window: int = 30, conditioned: bool = False,
                 dreams_per_refit: int = 300, hindsight_cap: int = 3000, seed: int = 0, decay: float = 0.0,
                 topk: int = 0, topk_fee: float = 0.1, prefix: bool = False, finish: bool = False,
                 newest_first: bool = False):
        """window: the policy is refit on only the last `window` certified programs (tracking, CAC-R C3):
        a short window held the frontier ~7 generations longer and roughly halved the compute growth needed
        to keep it flat (research/archive/notes/Unbounded.md). 0 = every certified program. With a symbolic library
        a short window is harmful: refit only on recent deep, macro-built programs, the policy put nearly all
        its mass on long macros and solved 0 of 24 fresh depth 2-5 tasks at budget 600 (15-16 of 24 when
        refit on all history; CPU replay, 9 Dec).
        decay: instead of a hard window, weight the k-th most recent certified program by decay**k (0 = off), so
        old programs fade without ever leaving: smooth tracking that cannot forget the shallow programs outright."""
        self.depth, self.budget, self.window, self.decay = depth, budget, window, decay
        self.topk, self.topk_fee = topk, topk_fee   # try only the topk cheapest symbols at a node (0 = all of them)
        # prefix: applying a macro also tests every prefix of it against the goal (free: the states are computed on the way)
        if prefix and not topk:
            raise ValueError("prefix-closed search lives in TopKSearch: set topk > 0")
        self.prefix = prefix
        # finish: a routine's child is also tried against every primitive (conditioned.TopKSearch._finish), charged
        if finish and not topk:
            raise ValueError("finishing a routine with one step lives in TopKSearch: set topk > 0")
        self.finish = finish
        if newest_first and not topk:
            raise ValueError("newest-first order lives in TopKSearch: set topk > 0")
        self.newest_first = newest_first
        self.base = step_symbols()
        self.steps = {s.name: s for s in self.base}
        self.policy = BigramPolicy()
        self.certified: list[tuple] = []
        self.evals = 0
        self.step_evals = 0     # the primitive steps those evaluations ran (a macro is one evaluation, many steps)
        self.macros: dict[str, Symbol] = {}
        self.templates: dict[str, list] = {}    # template name -> its filled-in versions (Symbols)
        # every macro body this channel ever had, by name: certified programs keep the names of macros that may
        # later be pruned, and expanding them must still give primitive steps
        self.bodies: dict[str, tuple] = {}
        # learning from failures (conditioned.py): a task-conditioned policy trained on hindsight relabels of
        # failed training searches, the certified programs against their real targets, and dreams
        self.cond = None
        if conditioned:
            from .conditioned import ConditionedPolicy
            self.cond = ConditionedPolicy([s.name for s in self.base])
        self.examples: list = []            # the training task's examples of each certified program
        self.hindsight: list = []           # (features, symbol) pairs from failed training searches
        self.dreams_per_refit, self.hindsight_cap = dreams_per_refit, hindsight_cap
        self._rng = random.Random(10_007 + seed)

    @staticmethod
    def make_symbol(name: str, chunk) -> Symbol:
        steps = tuple(_step(s) if isinstance(s, str) else s for s in chunk)
        return Symbol(name, tuple(str(s) for s in steps), (lambda c: (lambda xs: run_bounded(c, xs)))(steps))

    def add_macro(self, name: str, chunk) -> None:
        """A library helper whose behaviour equals a step chunk (Steps or step names, any length)."""
        if chunk and name not in self.macros:
            self.macros[name] = self.make_symbol(name, chunk)
            self.bodies[name] = self.macros[name].body

    def add_template(self, name: str, pattern) -> None:
        """A routine with parameters (symbolic.mine_templates): its filled-in versions `name@i` reach the search as
        symbols; `macros` keeps a placeholder under `name`, so retirement, the library cap and the reuse audit treat the
        template as one helper."""
        from .symbolic import template_instances
        if name in self.macros:
            return
        self.macros[name] = Symbol(name, tuple(str(x) for x in pattern), None)
        self.templates[name] = []
        for i, chunk in enumerate(template_instances(pattern)):
            sym = self.make_symbol(f"{name}{PARAM_SEP}{i}", chunk)
            self.templates[name].append(sym)
            self.bodies[sym.name] = sym.body

    def remove_macro(self, name: str) -> None:
        self.macros.pop(name, None)
        self.templates.pop(name, None)

    def refit(self) -> None:
        recent = self.certified[-self.window:] if self.window else self.certified
        # a partial use `macro~j` teaches the policy about `macro`
        # a partial use `macro~j` teaches the policy about `macro`, a version `tpl@i` about `tpl`
        self.policy.fit([tuple(base_name(n) for n in p) for p in recent] if self.prefix or self.templates else recent,
                        decay=self.decay or None)
        if self.cond is None:
            return
        from .conditioned import dreams, trajectories
        fns = {sym.name: sym.fn for sym in self.symbols()}
        if self.prefix:
            for prog in self.certified[-400:]:
                for n in prog:
                    if PREFIX_SEP in n and n not in fns and n in self.bodies:
                        fns[n] = self.make_symbol(n, self.bodies[n]).fn
        real = []
        for prog, ex in zip(self.certified[-400:], self.examples[-400:]):
            if ex is not None and all(n in fns for n in prog):
                real += [(f, base_name(n)) for f, n in
                         trajectories(prog, [x for x, _ in ex], fns, goal=[y for _, y in ex])]
        data = real + self.hindsight[-self.hindsight_cap:] + dreams(self.dreams_per_refit, self.symbols(),
                                                                    self.policy, self._rng)
        if self.templates:      # the conditioned policy, like the bigram, learns a template as one unit
            data = [(f, base_name(n)) for f, n in data]
        self._rng.shuffle(data)
        self.cond.train(data[:4000], seed=self._rng.randrange(1 << 30))

    def symbols(self) -> list[Symbol]:
        if not self.templates:
            return self.base + list(self.macros.values())
        return (self.base + [m for n, m in self.macros.items() if n not in self.templates]
                + [v for n in self.macros if n in self.templates for v in self.templates[n]])

    def searcher(self, budget: int | None = None):
        if self.topk:
            from .conditioned import TopKSearch
            return TopKSearch(self.depth, budget or self.budget, self.policy, self.cond, k=self.topk, fee=self.topk_fee,
                              prefix=self.prefix, finish=self.finish, newest_first=self.newest_first)
        if self.cond is not None:
            from .conditioned import ConditionedSearch
            return ConditionedSearch(self.depth, budget or self.budget, self.policy, self.cond)
        return GuidedSearch(self.depth, budget or self.budget, self.policy)

    def solve(self, task, budget: int | None = None, learn: bool = False) -> tuple | None:
        """learn: a training task, so a failed search leaves hindsight data (never for sealed or probe tasks)."""
        s = self.searcher(budget)
        p = s.solve(task.examples, self.symbols())
        self.evals += s.evals
        self.step_evals += getattr(s, "step_evals", 0)
        if p is None and learn and self.cond is not None:
            from .conditioned import trajectories
            fns = {sym.name: sym.fn for sym in self.symbols()}
            inputs = [x for x, _ in task.examples]
            for prog, _state in s.expanded:      # each expanded node solves the task "inputs -> its outputs"
                self.hindsight += trajectories(prog, inputs, fns)
            del self.hindsight[:-self.hindsight_cap]
        return p

    def steps_of(self, program: tuple, extra: dict | None = None) -> list[Step]:
        """Primitive steps of a program; `extra`: symbols not (yet) in the library, e.g. a candidate on trial."""
        bodies = {**self.bodies, **{n: m.body for n, m in self.macros.items()},
                  **{n: m.body for n, m in (extra or {}).items()}}
        out = []
        for name in program:
            out.extend(_step(st) for st in body_of(name, bodies))
        return out

    def verifies(self, program: tuple, task, extra: dict | None = None) -> bool:
        """The program on the task's examples and hidden tests, run directly (it is a DSL step sequence, not
        model-written code, so it needs no sandbox; the loop still certifies every hit with the executor)."""
        steps = self.steps_of(program, extra)
        return all(run_fast(steps, xs) == ys for xs, ys in task.examples + task.tests)

    def used(self, program: tuple) -> tuple[str, ...]:
        """The macros (library helpers) a program calls: the reuse audit used to record none for search hits."""
        return tuple(dict.fromkeys(base_name(n) for n in program if base_name(n) in self.macros))

    def code(self, program: tuple) -> str:
        """A `solve` that inlines each symbol's steps (no library needed at run time)."""
        lines = ["def solve(xs):"]
        bodies = {**self.bodies, **{n: m.body for n, m in self.macros.items()}}
        for name in program:
            body = body_of(name, bodies)
            for st in body:
                lines.append(f"    xs = {_code(st)}")
        lines.append("    return xs")
        return "\n".join(lines) + "\n"

    def record(self, program: tuple, task=None) -> None:
        for n in program:      # a partial use of a macro is a name of its own to the miner, which expands by `bodies`
            if PREFIX_SEP in n and n not in self.bodies:
                self.bodies[n] = body_of(n, {**self.bodies, **{m: x.body for m, x in self.macros.items()}})
        self.certified.append(tuple(program))
        self.examples.append(task.examples if task is not None else None)


def _step(step_name: str) -> Step:
    op, _, rest = step_name.partition("(")
    return Step(op, int(rest[:-1]) if rest else None)


def _code(step_name: str) -> str:
    return _step(step_name).code()
