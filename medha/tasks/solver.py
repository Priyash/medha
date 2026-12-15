"""The solver: write `solve(xs)` from input/output examples, optionally calling library helpers.

Cost accounting is the experiment's currency: every attempt adds its prompt and output tokens, and a
task's cost is the total spent up to (and including) the first attempt that passes the hidden tests.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from ..core.backends import LLMBackend
from .dsl import Task
from .library import Library, reasoning_state, solution_source
from ..core.sandbox import Executor

PROMPT = """Write a Python function `solve(xs)` that maps each input list to its output list.

Examples:
{examples}

Helper functions you may call (already defined):
{library}
{exemplars}
Rules: plain Python 3, no imports, no names starting with an underscore. Built-ins you can use: len, range,
sum, min, max, sorted, reversed, enumerate, zip, map, filter, any, all, abs, list, dict, set, tuple, int, bool,
str, round. Reply with one ```python block defining solve(xs).
{hint}"""


def _primitive_source() -> tuple[str, list[str]]:
    """The DSL's primitives as Python helpers the LLM may call (Config.llm_primitives): `add(xs, k)`, `sort(xs)`..."""
    from .dsl import PRIMITIVES
    defs, names = [], []
    for op, (ks, expr) in sorted(PRIMITIVES.items()):
        args = "xs, k" if ks != (None,) else "xs"
        defs.append(f"def {op}({args}):\n    return {expr.replace('{k}', 'k')}\n")
        names.append(op)
    return "\n".join(defs), names


PRIMITIVE_SOURCE, PRIMITIVE_NAMES = _primitive_source()


def primitive_listing() -> str:
    """One line per primitive for the prompt, with the parameter values the world uses."""
    from .dsl import PRIMITIVES
    out = []
    for op, (ks, expr) in sorted(PRIMITIVES.items()):
        if ks == (None,):
            out.append(f"{op}(xs)  # {expr}")
        else:
            out.append(f"{op}(xs, k)  # {expr.replace('{k}', 'k')}, k in {list(ks)}")
    return "\n".join(out)


def rejection_reason(found_solve: bool, reason: str, cut_off: bool = False) -> str:
    """Why a completion failed, in a form that aggregates: 'no solve()', 'reasoning cut off' (thinking mode: the
    budget ran out before </think>), 'wrong output', 'crashed or timed out', 'syntax error', 'call to unknown
    function', or the forbidden construct / attribute / name it used."""
    if not found_solve:
        return "reasoning cut off" if cut_off else "no solve()"
    if not reason:
        return "wrong output"
    for prefix in ("syntax error", "call to unknown function"):
        if reason.startswith(prefix):
            return prefix
    return reason


@dataclass
class Attempt:
    solved: bool
    cost: int            # tokens (prompt + output) until the first verified solution, or all spent
    samples: int
    code: str = ""
    used: tuple = ()
    program: tuple = ()  # the primitive steps, when the symbolic search found it (expert iteration renders it)


SHOWN_DIGITS = 4300    # Python's old int -> str limit: every value that could be printed before is shown as before


def shown_list(xs) -> str:
    """A list as str(list) gives it, except an integer past SHOWN_DIGITS digits is abbreviated: a prompt cannot
    use 5,000 digits (deep `square` chains make them), and a million would swamp the context."""
    def one(x) -> str:
        if isinstance(x, int) and x.bit_length() > 14_000 and len(s := str(abs(x))) > SHOWN_DIGITS:
            return f"<{'-' if x < 0 else ''}{len(s)}-digit integer>"
        return repr(x)
    return "[" + ", ".join(one(x) for x in xs) + "]" if isinstance(xs, list) else str(xs)


class Solver:
    def __init__(self, backend: LLMBackend, executor: Executor, samples: int = 8, max_tokens: int = 384,
                 temperature: float = 0.8, reveal_reference: bool = False, primitives: bool = False):
        """reveal_reference: only for the scripted pipeline test (the double reads the hidden program).
        primitives: the DSL's primitives are defined helpers the model may call, so it composes known functions
        instead of re-deriving each one in raw Python from four examples (Config.llm_primitives)."""
        self.backend, self.executor = backend, executor
        self.samples, self.max_tokens, self.temperature = samples, max_tokens, temperature
        self.reveal = reveal_reference
        self.primitives = primitives
        self.rejections: Counter = Counter()   # why completions failed (rejection_reason), over the solver's life

    def prompt(self, task: Task, library: Library, exemplars=()) -> str:
        ex = "\n".join(f"  {shown_list(xs)} -> {shown_list(ys)}" for xs, ys in task.examples)
        shown = ("\nSolved examples of similar tasks:\n" + "\n".join(exemplars) + "\n") if exemplars else ""
        hint = ("# reference: " + " | ".join(s.code() for s in task.steps)) if self.reveal else ""
        helpers = library.render()
        if self.primitives:
            helpers = primitive_listing() + ("" if not library.entries else "\n" + helpers)
        return PROMPT.format(examples=ex, library=helpers, exemplars=shown, hint=hint)

    def library_source(self, library: Library) -> tuple[str, list[str]]:
        """What a solution may call: the library's helpers, and the primitives if they are on."""
        if self.primitives:
            return PRIMITIVE_SOURCE + "\n" + library.source(), PRIMITIVE_NAMES + library.names
        return library.source(), library.names

    def attempt(self, task: Task, library: Library, exemplars=(), samples: int | None = None) -> Attempt:
        prompt = self.prompt(task, library, exemplars)
        return self._judge(task, library, self.backend.generate(prompt, samples or self.samples, self.max_tokens,
                                                                self.temperature))

    def attempt_many(self, tasks, library: Library, exemplars=(), samples: int | None = None) -> list[Attempt]:
        """`attempt` for tasks whose prompts do not depend on each other's outcome (same library and
        exemplars), sent to the backend as one batch. Results equal calling `attempt` on each in order."""
        tasks = list(tasks)
        prompts = [self.prompt(t, library, exemplars) for t in tasks]
        batches = self.backend.generate_batch(prompts, samples or self.samples, self.max_tokens, self.temperature)
        return [self._judge(t, library, comps) for t, comps in zip(tasks, batches)]

    def _judge(self, task: Task, library: Library, completions) -> Attempt:
        """Cost counts every completion up to and including the first one that passes the hidden tests."""
        cost, n = 0, 0
        for comp in completions:
            n += 1
            cost += comp.prompt_tokens + comp.output_tokens
            program = solution_source(comp.text)   # the whole answer: solve() with its helpers (library.py)
            if program is None:
                self.rejections[rejection_reason(False, "", reasoning_state(comp.text) == "cut_off")] += 1
                continue
            src, names = self.library_source(library)
            verdict = self.executor.verify(program, task.examples + task.tests, src, names)
            if verdict.ok:
                return Attempt(True, cost, n, program, tuple(library.count_uses(program)))
            self.rejections[rejection_reason(True, verdict.reason)] += 1
        return Attempt(False, cost, n)
