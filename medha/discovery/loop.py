"""The discovery loop as nodes over one RunState. Each node is a plain function, so it can be tested, switched off for
an ablation, and wired into LangGraph (graph.py) or run by the plain driver below. Both paths call the same nodes.

One generation:
    select     the parents and their inspirations. selection="weighted" (default): per island, ShinkaEvolve's weighted
               sampling. selection="puct": TTT-Discover's PUCT over the whole archive (select.py), islands x children
               parents per generation with no two from one lineage while the archive allows. Under "puct" the islands
               are not separate populations for selection: each child joins its parent's island, inspirations still
               come from that island, and island resets still retire and re-seed the worst half.
    prompt     one prompt per child
    propose    the LLM pool answers every prompt in one batch
    check      extract the program; refuse exact repeats (embedding novelty: step 3)
    evaluate   the cascade, in parallel worker processes, each child starting from the best construction so far
    archive    record every child; update the best construction; count the parent's children; tell the model router
               (if the proposer is one) whether each child beat its parent; give a learning proposer (test-time RL,
               ttrl.py) every (prompt, answer, fitness) so it can train before the next generation
    reflect    every `reflect_every` generations, notes for later prompts (a summary of what worked; step 3: by the LLM)
    reset      every `reset_every` generations, the worst half of the islands restart from a good one
"""

from __future__ import annotations

import hashlib
import random
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from . import prompt as prompts
from . import select
from .evaluate import Evaluator
from .problem import Problem
from .propose import Proposer
from .state import Program, RunState


SELECTIONS = ("weighted", "puct")


@dataclass(frozen=True)
class LoopConfig:
    islands: int = 4
    children_per_island: int = 4        # children per island per generation
    inspirations: int = 2
    generations: int = 10
    budget_s: float = 10.0               # full evaluation budget per program
    smoke_s: float = 2.0
    workers: int = 4                     # programs evaluated at once (CPU cores)
    hints: bool = False
    reset_every: int = 0                 # 0: never
    reflect_every: int = 0               # 0: never
    max_llm_calls: int = 0               # 0: no cap
    seed: int = 0
    deadline: float = 0.0                # epoch seconds: no generation starts after it (0: none)
    seed_programs: tuple[str, ...] = field(default_factory=tuple)   # empty: the identity search
    selection: str = "weighted"          # "weighted" (per island) | "puct" (global archive, select.puct_parents)
    diff_prob: float = 0.0               # share of children asked for SEARCH/REPLACE edits instead of a full program
    patience: int = 0                    # stop after this many generations without a relative gain of patience_tol (0: off)
    patience_tol: float = 1e-5
    group_size: int = 1                  # children that share one parent and one prompt (an RL group; 1: every child its own)

    def __post_init__(self):
        if self.selection not in SELECTIONS:
            raise ValueError(f"selection must be one of {SELECTIONS}, not {self.selection!r}")
        if self.group_size < 1 or (self.islands * self.children_per_island) % self.group_size:
            raise ValueError("group_size must divide islands x children_per_island")


IDENTITY = "def search(best, budget_s, seed):\n    return best\n"


@dataclass
class Child:
    """One child in flight through a generation's nodes."""
    island: int
    parent: int
    prompt: str = ""
    code: str | None = None
    model: str = ""
    tokens: int = 0
    gen_seconds: float = 0.0
    reason: str = ""
    diff: bool = False                   # asked for edits (prompt.DIFF_FORMAT)
    patch: str = "full"                  # what the answer was: "full" | "diff"
    answer: str = ""                     # the model's raw answer (what a learning proposer trains on)
    group: int = 0                       # children of one group share the parent and the prompt


def _code_key(code: str) -> str:
    return hashlib.sha256(" ".join(code.split()).encode()).hexdigest()


class Loop:
    """Holds what the nodes need besides the state: the problem, the model pool, the evaluator, the RNG."""

    def __init__(self, problem: Problem, proposer: Proposer, cfg: LoopConfig, evaluator: Evaluator | None = None):
        self.problem, self.proposer, self.cfg = problem, proposer, cfg
        self.evaluator = evaluator or Evaluator(problem, budget_s=cfg.budget_s, smoke_s=cfg.smoke_s)
        self.rng = random.Random(cfg.seed)

    # ------------------------------------------------------------------ start
    def init(self) -> RunState:
        st = RunState(self.problem.key, self.cfg.seed, self.cfg.islands, best_construction=self.problem.baseline())
        base = self.problem.evaluate(st.best_construction)
        st.best_value = base.value
        for i in range(self.cfg.islands):
            for code in self.cfg.seed_programs or (IDENTITY,):
                self._record(st, Child(i, -1, code=code, model="seed"), patch="seed")
        return st

    # ------------------------------------------------------------------ nodes
    def node_select(self, st: RunState) -> list[Child]:
        g = self.cfg.group_size
        if self.cfg.selection == "puct":
            heads = [Child(p.island, p.id) for p in select.puct_parents(st, st.islands * self.cfg.children_per_island // g)]
        else:
            heads = []
            for i in range(st.islands):
                for _ in range(self.cfg.children_per_island // g):
                    p = select.parent(st, i, self.rng)
                    if p is not None:
                        heads.append(Child(i, p.id))
        return [Child(h.island, h.parent, group=n) for n, h in enumerate(heads) for _ in range(g)]

    def node_prompt(self, st: RunState, kids: list[Child]) -> list[Child]:
        built: dict[int, Child] = {}                         # one prompt (and one diff draw) a group
        for k in kids:
            if k.group in built and self.cfg.group_size > 1:
                k.prompt, k.diff = built[k.group].prompt, built[k.group].diff
                continue
            par = st.by_id(k.parent)
            insp = select.inspirations(st, k.island, par.id, self.cfg.inspirations)
            k.diff = self.cfg.diff_prob > 0 and self.rng.random() < self.cfg.diff_prob   # no draw when off: same runs
            k.prompt = prompts.build(self.problem, par, insp, best_value=st.best_value, scratchpad=st.scratchpad,
                                     hints=self.cfg.hints, budget_s=self.cfg.budget_s, diff=k.diff)
            built[k.group] = k
        return kids

    def node_propose(self, st: RunState, kids: list[Child]) -> list[Child]:
        if self.cfg.max_llm_calls and st.ledger.llm_calls + len(kids) > self.cfg.max_llm_calls:
            kids = kids[: max(0, self.cfg.max_llm_calls - st.ledger.llm_calls)]
        if not kids:
            return kids
        for k, ans in zip(kids, self.proposer.propose([k.prompt for k in kids])):
            k.code, k.patch, why = prompts.extract(ans.text, st.by_id(k.parent).code)
            k.answer = ans.text
            k.model, k.tokens, k.gen_seconds = ans.model, ans.tokens, ans.seconds
            k.reason = why
            st.ledger.llm_calls += 1
            st.ledger.tokens += ans.tokens
            st.ledger.gen_seconds += ans.seconds
        return kids

    def node_check(self, st: RunState, kids: list[Child]) -> list[Child]:
        seen = {_code_key(p.code) for p in st.programs}
        for k in kids:
            if k.code is None:
                k.reason = k.reason or "no program in the answer"
            elif _code_key(k.code) in seen:
                k.reason = "repeat of an earlier program"
            else:
                seen.add(_code_key(k.code))
        return kids

    def node_evaluate(self, st: RunState, kids: list[Child]) -> list[tuple[Child, object]]:
        todo = [k for k in kids if not k.reason]
        start = st.best_construction
        seeds = [self.rng.randrange(2**31) for _ in todo]      # drawn in order, before the threads: reproducible
        with ThreadPoolExecutor(max(1, self.cfg.workers)) as ex:
            evals = list(ex.map(lambda ks: self.evaluator(ks[0].code, start, ks[1]), zip(todo, seeds)))
        by = dict(zip(map(id, todo), evals))
        return [(k, by.get(id(k))) for k in kids]

    def node_archive(self, st: RunState, results) -> RunState:
        learn = getattr(self.proposer, "feedback", None)       # a router learns which model / temperature pays off
        observe = getattr(self.proposer, "observe", None)      # a proposer that trains on the generation (test-time RL)
        rows = []
        for k, ev in results:
            p = self._record(st, k, ev)
            if learn is not None and k.model:
                learn(k.model, 1.0 if p.valid and p.fitness > st.by_id(k.parent).fitness else 0.0)
            rows.append((k.group, k.prompt, k.answer, p.fitness if p.valid else float("-inf")))
        trained = observe(rows) if observe is not None and rows else None
        # children carry the generation they were made in: count them before the counter moves on (the 15 Dec canary's
        # history said 0 valid children while 7 of 8 were valid)
        valid = [p for p in st.programs if p.generation == st.generation and p.valid and p.patch in ("full", "diff")]
        st.generation += 1
        st.history.append({"generation": st.generation, "best": st.best_value, "llm_calls": st.ledger.llm_calls,
                           "tokens": st.ledger.tokens, "eval_seconds": round(st.ledger.eval_seconds, 2),
                           "valid_children": len(valid), **({"train": trained} if trained else {})})
        return st

    def node_reflect(self, st: RunState) -> RunState:
        if not self.cfg.reflect_every or st.generation % self.cfg.reflect_every:
            return st
        top = sorted((p for p in st.programs if p.valid), key=lambda p: -p.fitness)[:3]
        fails = sorted(st.ledger.failures.items(), key=lambda kv: -kv[1])[:3]
        note = (f"after generation {st.generation}: best {st.best_value:.6g}; best programs came from "
                f"{', '.join(sorted({p.model for p in top}))}; most common failures: "
                f"{'; '.join(f'{k} ({v})' for k, v in fails) or 'none'}")
        st.scratchpad = (st.scratchpad + [note])[-5:]
        return st

    def node_reset(self, st: RunState) -> RunState:
        if self.cfg.reset_every and st.generation % self.cfg.reset_every == 0:
            select.reset_islands(st, self.rng)
        return st

    def done(self, st: RunState) -> bool:
        capped = self.cfg.max_llm_calls and st.ledger.llm_calls >= self.cfg.max_llm_calls
        late = self.cfg.deadline and time.time() >= self.cfg.deadline
        return st.generation >= self.cfg.generations or bool(capped) or bool(late) or self.plateaued(st)

    def plateaued(self, st: RunState) -> bool:
        """No relative gain of patience_tol in the best value over the last `patience` generations (the 16 Dec control was
        flat after ~20 of its 209 generations, so its last 180 told us nothing new)."""
        k = self.cfg.patience
        if not k or len(st.history) <= k:
            return False
        then, now = st.history[-k - 1]["best"], st.history[-1]["best"]
        if then != then or now != now:                                  # nan: no valid best yet
            return False
        return not self.problem.better(now, then) or abs(now - then) <= self.cfg.patience_tol * abs(then)

    # ------------------------------------------------------------------ the plain driver
    def generation(self, st: RunState) -> RunState:
        kids = self.node_select(st)
        kids = self.node_propose(st, self.node_prompt(st, kids))
        st = self.node_archive(st, self.node_evaluate(st, self.node_check(st, kids)))
        return self.node_reset(self.node_reflect(st))

    def run(self, st: RunState | None = None, save_to=None, log=print) -> RunState:
        st = st or self.init()
        while not self.done(st):
            st = self.generation(st)
            if save_to:
                st.save(save_to)
            log(f"[discovery] generation {st.generation}: best {st.best_value:.6g}, "
                f"{st.ledger.llm_calls} LLM calls, {st.ledger.eval_seconds:.0f} s of evaluation")
        return st

    # ------------------------------------------------------------------ bookkeeping
    def _record(self, st: RunState, k: Child, ev=None, patch: str | None = None) -> Program:
        patch = patch or k.patch
        p = Program(len(st.programs), k.code or "", k.island, None if k.parent < 0 else k.parent, st.generation,
                    model=k.model, patch=patch, tokens=k.tokens, gen_seconds=k.gen_seconds, reason=k.reason)
        if k.parent >= 0:
            st.by_id(k.parent).children += 1
        if ev is None and patch == "seed":
            ev = self.evaluator(p.code, st.best_construction, self.cfg.seed)
        if ev is not None:
            st.ledger.evaluations += 1
            st.ledger.eval_seconds += ev.seconds
            p.stage, p.eval_seconds, p.detail = ev.stage, ev.seconds, dict(ev.score.detail)
            if ev.score.valid:
                p.value, p.fitness = ev.score.value, self.problem.fitness(ev.score)
                if self.problem.better(ev.score.value, st.best_value):
                    st.best_value, st.best_construction, st.best_program = ev.score.value, ev.construction, p.id
            else:
                p.reason = ev.score.reason
        if p.reason:
            st.ledger.fail(p.reason)
        st.programs.append(p)
        return p


__all__ = ["Loop", "LoopConfig", "Child", "IDENTITY", "SELECTIONS"]
