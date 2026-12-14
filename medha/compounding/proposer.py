"""A task supply that does not run out: tasks the model proposes itself, kept only if they teach (14 Dec).

Every Medha task so far came from our generator, which caps what the loop can ever see (research/FRONTIER_REVIEW.md,
item 4). Here the model writes new programs; the sandbox runs them on random inputs, so every proposed task is correct by
construction (the program is its own reference solution) and needs no judge. Two filters decide what is kept:

  novelty       a behavioural fingerprint (outputs on fixed probe inputs) must differ from every task seen before, so
                renamings and re-derivations of known functions do not count as new
  learnability  the current solver's pass rate on it must lie in [lo, hi] (default 0.1-0.6): solved sometimes, not
                always. STP keeps conjectures the prover proves "barely"; Absolute Zero rewards the proposer with
                1 - pass rate when 0 < pass rate < 1. A task always solved teaches nothing; one never solved gives no signal.

The solver's samples used to measure the pass rate are kept, with their graded rewards, so they can be the same task's
GRPO group (rl.py): the filter costs no extra generation.

    TaskProposer      the model proposes programs (`def solve(xs)`), given examples of what is already known
    LibraryProposer   the control with no model: random compositions of the library's routines and the primitives
    NoveltyFilter     behavioural de-duplication against everything seen
    measure           a task's pass rate and every sample's graded reward, for the filter and for RL
    proposer_reward   Absolute Zero's learnability reward
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field

from .dsl import Step, Task
from .library import Library, solution_source
from .sandbox import Executor, static_check

_PROBE_RNG = random.Random(7_000)      # one generator for all probes (a fresh one per element would repeat one value)
PROBES = [[_PROBE_RNG.randint(0, 9) for _ in range(4 + i % 5)] for i in range(12)]

PROPOSE_PROMPT = """You invent practice problems for a programmer who solves list puzzles from input/output examples.

Write ONE new Python function `solve(xs)`: it takes a list of small non-negative integers and returns a list of integers.
It must be {difficulty} the known ones below and must not compute the same thing as any of them.
Rules: plain Python, no imports, no randomness, no printing, it must finish instantly on lists of up to 10 numbers.

Known problems:
{known}

Answer with the function only, in one ```python block."""

ANCHOR_PROMPT = """You invent practice problems for a programmer who solves list puzzles from input/output examples.

The programmer cannot yet solve these problems:
{targets}

Write ONE new Python function `solve(xs)`, a stepping stone towards one of them: it should do part of what that problem
does (one of its steps, or a simpler case of it), be easier to work out from examples, and not compute the same thing.
It takes a list of small non-negative integers and returns a list of integers.
Rules: plain Python, no imports, no randomness, no printing, it must finish instantly on lists of up to 10 numbers.

Answer with the function only, in one ```python block."""


@dataclass
class Proposal:
    task: Task
    code: str
    fingerprint: tuple
    source: str                                  # "llm" | "library"
    rate: float | None = None                    # the solver's pass rate, once measured
    samples: list = field(default_factory=list)  # (completion text, graded reward) pairs from measuring it


def fingerprint(outputs) -> tuple:
    return tuple(tuple(o) for o in outputs)


def _inputs(rng: random.Random, n: int) -> list[list[int]]:
    return [[rng.randint(0, 9) for _ in range(rng.randint(5, 8))] for _ in range(n)]


def task_from_program(code: str, executor: Executor, rng: random.Random, n_examples: int = 4, n_tests: int = 8,
                      source: str = "llm", uid: str | None = None) -> Proposal | None:
    """A task from a program: run on the probes (its fingerprint) and on fresh random inputs (its examples and hidden
    tests). None if it fails the sandbox's static check, crashes, returns anything but integer lists, or is trivial
    (the identity, a constant, or empty on most inputs)."""
    if static_check(code):
        return None
    xs = _inputs(rng, n_examples + n_tests)
    outs = executor.run(code, PROBES + xs)
    if outs is None or len(outs) != len(PROBES) + len(xs):
        return None
    if not all(isinstance(o, list) and all(isinstance(v, int) and not isinstance(v, bool) for v in o) for o in outs):
        return None
    probe_out, task_out = outs[:len(PROBES)], outs[len(PROBES):]
    if all(o == i for o, i in zip(probe_out, PROBES)):                 # the identity
        return None
    if len({tuple(o) for o in probe_out}) <= 1:                         # a constant
        return None
    if sum(1 for o in task_out if not o) > len(task_out) // 2:          # mostly empty: nothing to see
        return None
    if max((abs(v) for o in task_out for v in o), default=0) > 10 ** 6:  # unreadable numbers
        return None
    pairs = list(zip(xs, task_out))
    fp = fingerprint(probe_out)
    uid = uid or "p" + hashlib.sha1(repr(fp).encode()).hexdigest()[:10]
    return Proposal(Task(uid, (), pairs[:n_examples], pairs[n_examples:], {"proposed": source, "code": code}),
                    code, fp, source)


class NoveltyFilter:
    """Remembers every task's fingerprint; a proposal is new only if no earlier task computes the same on the probes."""

    def __init__(self, executor: Executor | None = None):
        self.seen: set = set()
        self.executor = executor or Executor()

    def add_task(self, task: Task) -> None:
        """A task with a known step program (a world task) or reference code (a proposal)."""
        if task.steps:
            from .dsl import run_steps
            self.seen.add(fingerprint([run_steps(task.steps, list(x)) for x in PROBES]))
        elif task.meta.get("code"):
            outs = self.executor.run(task.meta["code"], PROBES)
            if outs is not None:
                self.seen.add(fingerprint(outs))

    def new(self, p: Proposal) -> bool:
        return p.fingerprint not in self.seen

    def keep(self, p: Proposal) -> bool:
        if not self.new(p):
            return False
        self.seen.add(p.fingerprint)
        return True


class TaskProposer:
    """The model proposes programs. `known`: short descriptions of what it already solves (examples of solved tasks),
    so it is asked for something different and (slightly) harder."""

    def __init__(self, backend, executor: Executor | None = None, n_examples: int = 4, n_tests: int = 8, seed: int = 0,
                 max_tokens: int = 384, temperature: float = 1.0):
        self.backend, self.executor = backend, executor or Executor()
        self.n_examples, self.n_tests = n_examples, n_tests
        self.rng = random.Random(90_000 + seed)
        self.max_tokens, self.temperature = max_tokens, temperature
        self.stats = {"asked": 0, "parsed": 0, "valid": 0}

    @staticmethod
    def describe(task: Task, pairs: int = 2) -> str:
        return "  " + "; ".join(f"{x} -> {y}" for x, y in list(task.examples)[:pairs])

    def prompt(self, known: list[Task], difficulty: str = "a little harder than", anchored: bool = False,
               avoid: list[Task] = ()) -> str:
        """anchored (STP): `known` are tasks the solver fails, and the proposal is a stepping stone towards one of them,
        so the supply stays relevant to the hard targets instead of drifting to cheap novelty ("add 1", "add 2" ...)."""
        lines = "\n".join(self.describe(t, 3 if anchored else 2) for t in known[:6 if anchored else 8]) or "  (none yet)"
        text = ANCHOR_PROMPT.format(targets=lines) if anchored else PROPOSE_PROMPT.format(difficulty=difficulty,
                                                                                           known=lines)
        if avoid:      # problems already proposed: name them so the next one differs (Absolute Zero's references)
            text += "\n\nAlready proposed (yours must compute something different):\n" + "\n".join(
                self.describe(t) for t in avoid)
        return text

    def propose(self, known: list[Task], n: int) -> list[Proposal]:
        comps = self.backend.generate(self.prompt(known), n, self.max_tokens, self.temperature)
        self.stats["asked"] += n
        out = []
        for c in comps:
            code = solution_source(c.text)
            if code is None:
                continue
            self.stats["parsed"] += 1
            p = task_from_program(code, self.executor, self.rng, self.n_examples, self.n_tests, "llm")
            if p is not None:
                self.stats["valid"] += 1
                out.append(p)
        return out


class LibraryProposer:
    """The control with no model: new programs composed from known pieces (the library's routines, as step chunks, and
    the primitives). It can only recombine what is known, so it measures what a supply that does not reach beyond the
    library is worth."""

    def __init__(self, routines: list[tuple] = (), executor: Executor | None = None, n_examples: int = 4,
                 n_tests: int = 8, seed: int = 0, max_parts: int = 3):
        from .dsl import PRIMITIVES
        self.prims = [(Step(op, k),) for op, (ks, _) in PRIMITIVES.items() for k in ks]
        self.routines = [tuple(r) for r in routines]
        self.executor = executor or Executor()
        self.rng = random.Random(91_000 + seed)
        self.n_examples, self.n_tests, self.max_parts = n_examples, n_tests, max_parts

    def propose(self, known: list[Task], n: int) -> list[Proposal]:
        out = []
        pool = self.routines + self.prims
        for _ in range(n):
            steps = tuple(s for _ in range(self.rng.randint(2, self.max_parts)) for s in self.rng.choice(pool))
            body = "\n".join(f"    xs = {s.code()}" for s in steps)
            p = task_from_program(f"def solve(xs):\n{body}\n    return xs\n", self.executor, self.rng,
                                  self.n_examples, self.n_tests, "library")
            if p is not None:
                out.append(p)
        return out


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


def measure(solver, task: Task, k: int) -> tuple[float, list[tuple[str, float]]]:
    """The solver's pass rate on a task (share of k samples whose solve() passes every case) and each sample's graded
    reward, from one batch of k samples with no library."""
    empty = Library()
    comps = solver.backend.generate(solver.prompt(task, empty), k, solver.max_tokens, solver.temperature)
    src, names = solver.library_source(empty)
    samples = [(c.text, graded_reward(solver.executor, task, c.text, src, names)) for c in comps]
    return sum(1 for _, r in samples if r >= 1.0) / max(1, len(samples)), samples


def learnable(rate: float, lo: float = 0.1, hi: float = 0.6) -> bool:
    return lo <= rate <= hi


def proposer_reward(rate: float) -> float:
    """Absolute Zero's reward for a proposed task: 1 - pass rate if the solver sometimes but not always solves it."""
    return 1.0 - rate if 0.0 < rate < 1.0 else 0.0


__all__ = ["Proposal", "TaskProposer", "LibraryProposer", "NoveltyFilter", "task_from_program", "graded_reward",
           "measure", "learnable", "proposer_reward", "PROBES"]
