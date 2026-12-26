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
    promote    (off unless promote_k > 0) AlphaEvolve's evaluation cascade, one stage further: the promote_k valid
               children of this generation with the largest fitness gain over their parent are re-run for promote_s
               seconds from the best construction so far; each re-run is recorded as its own program (patch "promoted", parent: the
               child) and in the generation's history row.
               Hybrid-aware promotion (off unless refine_k > 0; structured problems with a classical refiner, e.g.
               6.4bs): the loop selects on a family's own fitted score, but records come from the classical refinement
               afterwards (lbfgs_6_4.py), so the refine_k best children also get that refinement in process,
               deterministic (budgeted in iterations, refine_n / refine_iters / refine_cycles); the refined exact value
               feeds the record track and is the fitness of a refined copy (patch "promoted"), so selection ranks
               refined families by it; children are still compared with a refined parent's grade
               (grading.comparable_fitness). Recorded in the child's and the copy's detail and the history row.
    reflect    every `reflect_every` generations, notes for later prompts (a summary of what worked; step 3: by the LLM)
    reset      every `reset_every` generations, the worst half of the islands restart from a good one

Proposal-quality options (all off by default; off, the run is exactly the one without them), for small models whose every
proposal is precious:
    feedback           the parent's evaluator feedback in its prompt (evaluate.feedback: the problem's diagnostics of the
                       construction it returned, whether it improved its start, runtime against budget, failure)
    tolerant_diff      check: SEARCH/REPLACE answers that did not apply exactly are repaired (prompt.repair: loose
                       markers, whitespace-normalised, then a unique fuzzy match >= fuzzy_threshold); the path each edit
                       took is recorded in the program's detail ("diff_match", "edit_paths")
    novelty            check: a child whose normalised code is >= this similar to a valid archived program (or an
                       accepted sibling) is rejected before evaluation, reason "near-duplicate: ..." (novelty.py).
                       Value mode only: in graded mode the check is behavioural instead (19 Dec 2026: the text filter
                       discarded all five correct one-line fixes of the 6.60p seed, similarity 0.998): exact repeats are
                       still refused, every other child is graded, and one whose grade equals its parent's bit for bit
                       is labelled detail["behaviour"] = "behaviourally identical to its parent" (grading.IDENTICAL):
                       archived, but never counted as beating its parent
    meta_every         archive: every N generations, rule-based lineage notes (evaluate.lineage_notes), shown in prompts
    max_prompt_tokens  prompt: a token budget (estimated); inspirations are cut first (prompt.build)
With any of them on, a child whose program is its parent's unchanged is refused as "unchanged copy of the parent"
(otherwise: "repeat of an earlier program", as for any other repeat), each child's IDEA: line (prompt.idea_line) is kept
in its detail ("idea"), and the prompt lists what recent children of the parent (and of the run) tried and how each fared
(tried_lines), saying that copies are rejected (the 18 Dec pilot: 20 of 48 children were unchanged copies of the parent).
With any of them on, each generation's history row also counts near-duplicates, diff-match paths and prompt sizes.

Small-model options (all off by default; off, prompts and runs are exactly the ones without them), from the 18 Dec
proposal study (results/proposal_study, scripts/eval/proposal_study.py: Qwen3-8B copied the inspiration programs it was
shown, gave nearly the same answer to the same prompt, made timid edits, and broke whole policies it rewrote):
    inspiration_mode   "summary": inspirations are shown as one-line idea summaries with their scores (what changed
                       against their own parent, prompt.describe_change, and their IDEA: line), never as code
    directions         each child gets a search direction from a fixed list (the problem's search_directions, else
                       prompt.DIRECTIONS), cycling deterministically over the children of a generation and across
                       generations, and a per-child request id (nonce), so otherwise-equal prompts differ
    hook_mode          the answer rewrites only ONE named function of the parent (the problem's editable_hooks; the one
                       tied to the child's direction, problem.hook_for), spliced back by name (prompt.splice_function),
                       then checked by check_program as any child; needs a problem with editable_hooks
    helpers            the problem's helper_api (the engine's safe helpers) listed in the prompt
    guidance           the problem's worked_guidance: short prose descriptions of substantive edits (no code)
The direction, hook and request id of each child are kept in its detail ("direction", "hook", "nonce"), and so is its
IDEA: line.

The run starts from problem.baseline(), or from a construction file (start_from: e.g. the current record).

Program grading (fitness="graded", grading.py; default "value" is the behaviour above, unchanged): every program (seeds,
children, control children alike) is run as a search method on each case of the problem's fixed benchmark (fixed starts,
budgets and per-case seeds), in parallel sandboxed runs, and its archive fitness (and value) is the aggregate grade; the
per-case results, the grade and its gain over the seed program's grade are in its detail, and the prompt states the
objective (grading.objective). The record track stays separate: a case run on the target instance that beats the best
construction still replaces it, and promotion (promote_k) re-runs the top graded children on the target instance (from
Benchmark.promote_start: the best construction, or from scratch for 6.60p). Each history row gets a "grade" block.

Framed problems (optional Problem hooks, problems/no_five_sphere_policy.py): when the problem defines program_view, a
proposal edits only that view of its parent (prompts show it; answers are extracted against it with the problem's
editable_entry and spliced back by program_from_view) and the novelty filter compares views; when it defines
check_program(code), node_check refuses a child for the reason it returns, before any evaluation. Problems without these
hooks run exactly as before.

Answer-format problems (optional hooks, problems/signed_search_genome.py, 6.4bg: every child is a genome in a ```json
block): build_prompt(st, parent, noise=..., **options) replaces prompt.build (it gets the same option keywords and uses
what applies); answer_program(text, parent) -> (program, patch, reason, info) replaces the code extraction (info, e.g. the
genome, goes into the child's detail); seed_info(code) -> dict goes into a seed program's detail.

Graded-children cap (max_graded > 0, PREREG_64bg's K_max): the run stops once that many children have been graded
(graded_children: not a seed, not a migrant copy, with graded cases: the children scripts/eval/analyze_64bp.py counts);
in the generation that reaches it, children beyond the cap are not graded (reason OVER_CAP, 0 units), so a run has
exactly max_graded graded children.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from ..gateway.client import FAILED
from . import evaluate as feedback_
from . import grading
from . import prompt as prompts
from . import select
from .evaluate import Evaluator
from .grading import FITNESSES, Benchmark, Grader, GradedEvaluation
from .novelty import NoveltyFilter
from .problem import Problem, Score
from .propose import Proposer
from .state import Program, RunState


SELECTIONS = ("weighted", "puct")
INSPIRATION_MODES = ("code", "summary")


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
    max_failed_streak: int = 40          # stop when this many model calls in a row fail (0: never): a dead server must
                                         # end a run loudly (18 Dec: 2,195 empty answers in a row went unnoticed)
    seed: int = 0
    deadline: float = 0.0                # epoch seconds: no generation starts after it (0: none)
    seed_programs: tuple[str, ...] = field(default_factory=tuple)   # empty: the identity search
    selection: str = "weighted"          # "weighted" (per island) | "puct" (global archive, select.puct_parents)
    diff_prob: float = 0.0               # share of children asked for SEARCH/REPLACE edits instead of a full program
    patience: int = 0                    # stop after this many generations without a relative gain of patience_tol (0: off)
    patience_tol: float = 1e-5
    group_size: int = 1                  # children that share one parent and one prompt (an RL group; 1: every child its own)
    start_from: str = ""                 # a construction file to start from ("": problem.baseline())
    promote_k: int = 0                   # children re-run with the long budget after each generation (0: no promotion)
    promote_s: float = 300.0             # the promotion budget per child
    # hybrid-aware promotion (structured problems with a refiner; off unless refine_k > 0): after each generation the
    # refine_k best children get the problem's deterministic classical refinement; the refined exact value feeds the
    # record track and is the fitness of a refined copy of the child (patch "promoted"), which selection then uses
    refine_k: int = 0
    refine_n: int = 1200                 # the refinement's resolution (the family's fitted heights are resampled)
    refine_iters: int = 400              # L-BFGS steps at most per sharpness stage
    refine_cycles: int = 60              # kick-and-rerun cycles after the continuation (~1.3 s each at n = 1200)
    # proposal quality (module docstring); every one off by default
    feedback: bool = False               # the parent's evaluator feedback in its prompt
    tolerant_diff: bool = False          # repair SEARCH/REPLACE answers that do not apply exactly
    fuzzy_threshold: float = prompts.FUZZY_THRESHOLD
    novelty: float = 0.0                 # near-duplicate similarity threshold (0: off; e.g. 0.995)
    meta_every: int = 0                  # lineage notes every N generations (0: off)
    max_prompt_tokens: int = 0           # estimated prompt-token budget (0: none)
    substantive: bool = False            # ask for one named, substantive change (an IDEA: line), not constant tweaks
    # program grading (grading.py)
    fitness: str = "value"               # "value": one run from the best construction | "graded": the benchmark grade
    grade_budget_s: float = 0.0          # graded: every case's budget (0: the benchmark's own)
    # small-model options (module docstring); every one off by default
    inspiration_mode: str = "code"       # "code" | "summary": inspirations as idea summaries with scores, never code
    directions: bool = False             # each child a different search direction (cycled), plus a request-id line
    hook_mode: bool = False              # the answer rewrites one named function of the parent, spliced back by name
    helpers: bool = False                # the problem's safe-helper API in the prompt
    guidance: bool = False               # prose descriptions of substantive edits in the prompt
    max_graded: int = 0                  # stop at this many graded children (0: no cap; module docstring)

    @property
    def small(self) -> bool:
        """Any small-model option on."""
        return bool(self.inspiration_mode != "code" or self.directions or self.hook_mode or self.helpers
                    or self.guidance)

    @property
    def quality(self) -> bool:
        """Any proposal-quality option on."""
        return bool(self.feedback or self.tolerant_diff or self.novelty or self.meta_every or self.max_prompt_tokens
                    or self.substantive)

    def __post_init__(self):
        if self.selection not in SELECTIONS:
            raise ValueError(f"selection must be one of {SELECTIONS}, not {self.selection!r}")
        if self.group_size < 1 or (self.islands * self.children_per_island) % self.group_size:
            raise ValueError("group_size must divide islands x children_per_island")
        if self.promote_k < 0 or (self.promote_k and self.promote_s <= 0):
            raise ValueError("promote_k must be >= 0, and promote_s > 0 when promoting")
        if self.refine_k < 0 or (self.refine_k and (self.refine_n < 2 or self.refine_iters < 1
                                                     or self.refine_cycles < 0)):
            raise ValueError("refine_k must be >= 0; refining needs refine_n >= 2, refine_iters >= 1, refine_cycles >= 0")
        if not 0 <= self.novelty <= 1 or not 0 < self.fuzzy_threshold <= 1:
            raise ValueError("novelty must be in [0, 1] (0: off) and fuzzy_threshold in (0, 1]")
        if self.meta_every < 0 or self.max_prompt_tokens < 0:
            raise ValueError("meta_every and max_prompt_tokens must be >= 0")
        if self.fitness not in FITNESSES or self.grade_budget_s < 0:
            raise ValueError(f"fitness must be one of {FITNESSES}, and grade_budget_s >= 0")
        if self.inspiration_mode not in INSPIRATION_MODES:
            raise ValueError(f"inspiration_mode must be one of {INSPIRATION_MODES}, not {self.inspiration_mode!r}")
        if self.max_graded < 0:
            raise ValueError("max_graded must be >= 0 (0: no cap)")

    @property
    def graded(self) -> bool:
        return self.fitness == "graded"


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
    info: dict = field(default_factory=dict)   # proposal-quality bookkeeping, copied into the program's detail


def load_construction(problem: Problem, path: str | Path):
    """A construction from a JSON file, checked by the problem. Accepts the bare construction (best.json), a dict
    holding it under "construction", or a record file with extra keys (data/constructions/*.json: score, method...), from which
    only the keys of the problem's own format are kept (or "heights", for problems whose construction is a list)."""
    d = json.loads(Path(path).read_text())
    base = problem.baseline()
    if isinstance(d, dict) and "construction" in d:
        d = d["construction"]
    if isinstance(base, dict) and isinstance(d, dict):
        d = {k: d[k] for k in base if k in d}
    elif isinstance(base, (list, tuple)) and isinstance(d, dict):
        d = d.get("heights")
    score = problem.evaluate(d)
    if not score.valid:
        raise ValueError(f"{path} is not a valid construction for problem {problem.key}: {score.reason}")
    return d


def _code_key(code: str) -> str:
    return hashlib.sha256(" ".join(code.split()).encode()).hexdigest()


UNCHANGED = "unchanged copy of the parent"
OVER_CAP = "not graded: the run reached its cap of graded children (max_graded)"
ENV_FAIL_RUN = 12              # this many consecutive programs failing with an import error stop the run
ENV_ERRORS = ("ModuleNotFoundError", "ImportError: ")


def environment_broken(st) -> str:
    """The import error if the last ENV_FAIL_RUN programs all failed with one (26 Dec 2026: macOS's /tmp cleanup deleted
    numpy under running jobs; every child then failed to import it and three runs spun for 12 h grading nothing)."""
    tried = [p for p in st.programs if not str(p.reason or "").startswith("repeat of an earlier program")]
    last = tried[-ENV_FAIL_RUN:]                 # repeats cost nothing and were interleaved in the 26 Dec failure
    if len(last) < ENV_FAIL_RUN:
        return ""
    reasons = [str(p.reason or "") for p in last]
    if all(any(e in r for e in ENV_ERRORS) for r in reasons):
        return reasons[-1][:120]
    return ""
TRIED_FROM_PARENT = 5                    # tried_lines: the parent's latest children shown
TRIED_FROM_RUN = 3                       # ... and the run's latest other children with an IDEA: line


def graded_children(st: RunState) -> list[Program]:
    """The children that consumed optimiser units, as scripts/eval/analyze_64bp.py counts them: not a seed, not an island
    migrant copy, with graded cases."""
    return [p for p in st.programs if p.patch not in ("seed", "migrant") and p.parent is not None
            and (p.detail or {}).get("cases")]


def _outcome(st: RunState, p: Program, noise: float) -> str:
    """How a child fared, in a few words, for tried_lines."""
    if p.valid:
        par = st.by_id(p.parent) if p.parent is not None else None
        if par is None or not par.valid:
            return f"valid, score {p.fitness:.6g}"
        if grading.identical_to_parent(p):
            return f"valid, {grading.IDENTICAL} (the same grade, {p.fitness:.6g}): the change had no effect"
        pf = grading.comparable_fitness(par)
        verdict = "beat its parent" if p.fitness > pf + noise else "did not beat its parent"
        return f"valid, {verdict} ({p.fitness:.6g} vs {pf:.6g})"
    if p.reason == UNCHANGED:
        return "rejected: an unchanged copy of its parent"
    if p.reason.startswith("repeat of"):
        return "rejected: a repeat of an earlier program"
    if p.reason.startswith("near-duplicate"):
        return "rejected: a near-copy of an earlier program"
    return f"failed: {' '.join(p.reason.split())[:90]}"


def tried_lines(st: RunState, par: Program, noise: float = 0.0) -> list[str]:
    """The latest children of `par` (any outcome) and the run's latest other children that named an idea: their IDEA:
    line (or what kind of answer it was) and how each fared (_outcome). Empty for a parent with no children and a run
    with no ideas yet, so a first prompt is unchanged."""
    kids = [p for p in st.programs if p.patch in ("full", "diff")]
    mine = [p for p in kids if p.parent == par.id][-TRIED_FROM_PARENT:]
    others = [p for p in kids if p.parent != par.id and p.detail.get("idea")][-TRIED_FROM_RUN:]
    out = []
    for p, whose in [(p, "this program") for p in mine] + [(p, "another program") for p in others]:
        idea = p.detail.get("idea") or (f"(no IDEA line; a new {p.detail['hook']}())" if p.detail.get("hook") else
                                        "(no IDEA line; a set of edits)" if p.patch == "diff" else
                                        "(no IDEA line; a full rewrite)")
        out.append(f"from {whose}: {idea} -> {_outcome(st, p, noise)}")
    return out


def refined_note(p: Program) -> str:
    """One prompt line for a parent whose family was refined (refine_k): what the refinement reached."""
    d = p.detail
    return (f"This program's family was also refined classically (L-BFGS on all {d.get('refined_n')} free heights, "
            f"starting from its fitted heights, score {d.get('refined_from', float('nan')):.8g}): it reached "
            f"{d['refined_value']:.10g}. Selection ranks refined families by that value; a child is still judged by its "
            "own grade against this program's grade.")


class ModelUnavailable(RuntimeError):
    """The model stopped answering (max_failed_streak calls in a row failed): the run stops instead of filling its archive
    with empty answers."""


class Loop:
    """Holds what the nodes need besides the state: the problem, the model pool, the evaluator, the RNG."""

    def __init__(self, problem: Problem, proposer: Proposer, cfg: LoopConfig, evaluator: Evaluator | None = None):
        self.problem, self.proposer, self.cfg = problem, proposer, cfg
        self.evaluator = evaluator or Evaluator(problem, budget_s=cfg.budget_s, smoke_s=cfg.smoke_s)
        self.rng = random.Random(cfg.seed)
        self._failed_streak = 0
        self.promoter: Evaluator | None = None                # node_promote's long-budget evaluator (made on first use)
        if cfg.refine_k and not getattr(problem, "can_refine", False):
            raise ValueError(f"refine_k needs a structured problem with a classical refiner (problem {problem.key} has "
                             "none)")
        self._targets: dict[int, object] = {}                   # refine_k: this generation's children's constructions
        self._refined_codes: set[str] = set()                   # refine_k: families already refined in this process
        self.view = getattr(problem, "program_view", None)          # a framed problem's editable block (or None)
        if cfg.hook_mode and not hasattr(problem, "editable_hooks"):
            raise ValueError(f"hook_mode needs a problem with editable_hooks (problem {problem.key} has none)")
        # the text near-duplicate filter: value mode only (graded mode labels behavioural twins after grading instead)
        self.novelty = NoveltyFilter(cfg.novelty, view=self.view) if cfg.novelty and not cfg.graded else None
        self.bench: Benchmark | None = None                          # graded mode: the benchmark and its runner
        self.grader: Grader | None = None
        self._seed_grades: dict[str, GradedEvaluation] = {}          # a seed program is graded once, not per island
        if cfg.graded:
            self.bench = Benchmark(problem, cfg.grade_budget_s)
            self.grader = Grader(problem, self.bench, runner=getattr(self.evaluator, "runner", None), smoke_s=cfg.smoke_s)

    # ------------------------------------------------------------------ start
    def init(self) -> RunState:
        start = load_construction(self.problem, self.cfg.start_from) if self.cfg.start_from else self.problem.baseline()
        st = RunState(self.problem.key, self.cfg.seed, self.cfg.islands, best_construction=start)
        base = self.problem.evaluate(st.best_construction)
        st.best_value = st.start_value = base.value
        if self.cfg.graded:                                  # every distinct seed graded once, its cases in parallel
            codes = list(dict.fromkeys(self.cfg.seed_programs or (IDENTITY,)))
            self._seed_grades = dict(zip(codes, self.grader.grade_all(codes, self.cfg.workers)))
        seed_info = getattr(self.problem, "seed_info", None)          # an answer-format problem's seed detail
        for i in range(self.cfg.islands):
            for code in self.cfg.seed_programs or (IDENTITY,):
                info = dict(seed_info(code)) if callable(seed_info) else {}
                p = self._record(st, Child(i, -1, code=code, model="seed", info=info), patch="seed")
                if self.cfg.graded and st.seed_grade != st.seed_grade and p.valid:
                    st.seed_grade = p.fitness                # the first seed program: what "gain over seed" is against
        if self.cfg.graded:
            for p in st.programs:
                if p.valid:
                    p.detail["gain_over_seed"] = p.fitness - st.seed_grade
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
                k.info = dict(built[k.group].info)
                continue
            par = st.by_id(k.parent)
            insp = select.inspirations(st, k.island, par.id, self.cfg.inspirations)
            k.diff = not self.cfg.hook_mode and self.cfg.diff_prob > 0 and self.rng.random() < self.cfg.diff_prob
            extra = self._prompt_extras(st, par) if self.cfg.quality else {}    # (no draw when off: same runs)
            if self.cfg.small:
                extra.update(self._small_extras(st, k, par, insp))
            if self.cfg.graded:                              # graded: say what improvement means; scores are grades
                best = max((grading.comparable_fitness(p) for p in st.programs if p.valid), default=float("nan"))
                extra["objective"] = grading.objective(self.bench, par, seed_grade=st.seed_grade, best_grade=best)
                if "refined_value" in par.detail:            # refine_k: say what the parent's family refined to
                    extra["objective"] += "\n" + refined_note(par)
            custom = getattr(self.problem, "build_prompt", None)     # an answer-format problem's own prompt
            if callable(custom):
                k.prompt = custom(st, par, noise=self.bench.noise if self.cfg.graded else 0.0, **extra)
            else:
                k.prompt = prompts.build(self.problem, par, insp, best_value=best if self.cfg.graded else st.best_value,
                                         scratchpad=st.scratchpad, hints=self.cfg.hints, budget_s=self.cfg.budget_s,
                                         diff=k.diff, **extra)
            if self.cfg.quality:
                k.info.update(prompt_tokens=prompts.estimate_tokens(k.prompt), asked_diff=k.diff)
            built[k.group] = k
        return kids

    def _small_extras(self, st: RunState, k: Child, par: Program, insp: list[Program]) -> dict:
        """The small-model prompt options for child k (module docstring); its direction, hook and nonce go to k.info."""
        cfg, extra = self.cfg, {}
        if cfg.inspiration_mode == "summary":
            extra["inspiration_summaries"] = [self.inspiration_summary(st, p) for p in insp]
        if cfg.helpers:
            extra["helpers"] = True
        if cfg.guidance:
            extra["guidance"] = tuple(getattr(self.problem, "worked_guidance", ()))
        if cfg.directions or cfg.hook_mode:
            dirs = getattr(self.problem, "search_directions", None) or prompts.DIRECTIONS
            groups = max(1, cfg.islands * cfg.children_per_island // cfg.group_size)
            name, hook, what = dirs[(st.generation * groups + k.group) % len(dirs)]
            if cfg.directions:
                nonce = hashlib.sha256(f"{cfg.seed}:{st.generation}:{k.group}".encode()).hexdigest()[:8]
                extra.update(direction=prompts.direction_text(name, what), nonce=f"g{st.generation}.c{k.group}.{nonce}")
                k.info.update(direction=name, nonce=extra["nonce"])
            if cfg.hook_mode:
                hook = self.problem.hook_for(hook or self.problem.editable_entry, par.code)
                extra.update(hook=hook, hook_signature=self.problem.editable_hooks(par.code)[hook])
                k.info.update(hook=hook)
        return extra

    def inspiration_summary(self, st: RunState, p: Program) -> str:
        """Summary mode: an inspiration as one line, its score (grade) and its parent's, what it changed against its
        parent (prompt.describe_change) and its IDEA: line; never its code."""
        label = "grade" if self.cfg.graded else "score"
        if p.detail.get("refined") and p.parent is not None:  # a refined copy (refine_k): summarise the child it copies
            p = st.by_id(p.parent)
        par = st.by_id(p.parent) if p.parent is not None else None
        view = self.view or (lambda c: c)
        if par is None:
            what = "a seed program of this run" if p.patch == "seed" else "a program with no recorded parent"
        else:
            what = prompts.describe_change(view(par.code), view(p.code))
        head = f"{label} {p.value:.6g}" + (f" (its parent {par.value:.6g})" if par is not None and par.valid else "")
        if isinstance(p.detail.get("refined_value"), (int, float)):          # refine_k
            head += f", refined classically to {p.detail['refined_value']:.8g}"
        idea = p.detail.get("idea")
        return f"{head}: {what}" + (f'; its stated idea: "{idea}"' if idea else "")

    def _prompt_extras(self, st: RunState, par: Program) -> dict:
        cfg = self.cfg
        extra: dict = {"max_prompt_tokens": cfg.max_prompt_tokens}
        if cfg.substantive:
            extra["substantive"] = True
        if cfg.feedback:
            extra["feedback"] = feedback_.feedback(self.problem, par, budget_s=cfg.budget_s, smoke_s=cfg.smoke_s)
        if cfg.meta_every:
            extra["meta"] = next((h["meta"] for h in reversed(st.history) if h.get("meta")), [])
        extra["tried"] = tried_lines(st, par, self.bench.noise if cfg.graded else 0.0)
        return extra

    def node_propose(self, st: RunState, kids: list[Child]) -> list[Child]:
        if self.cfg.max_llm_calls and st.ledger.llm_calls + len(kids) > self.cfg.max_llm_calls:
            kids = kids[: max(0, self.cfg.max_llm_calls - st.ledger.llm_calls)]
        if not kids:
            return kids
        context = getattr(self.proposer, "set_context", None)   # a no-LLM proposer that builds on programs (optional)
        if callable(context):
            context([st.by_id(k.parent) if k.parent is not None and k.parent >= 0 else None for k in kids],
                    sorted((p for p in st.programs if p.valid), key=lambda p: p.fitness, reverse=True))
        for k, ans in zip(kids, self.proposer.propose([k.prompt for k in kids])):
            self._failed_streak = self._failed_streak + 1 if ans.text.startswith(FAILED) else 0
            if self.cfg.max_failed_streak and self._failed_streak >= self.cfg.max_failed_streak:
                raise ModelUnavailable(f"{self._failed_streak} model calls in a row failed; the last said: {ans.text[:200]}")
            answer = getattr(self.problem, "answer_program", None)   # an answer-format problem (e.g. a genome)
            if callable(answer):
                k.code, k.patch, why, info = answer(ans.text, st.by_id(k.parent))
                k.info.update(info)
            elif k.info.get("hook"):
                k.code, k.patch, why = self._extract_hook(ans.text, st.by_id(k.parent).code, k)
            else:
                k.code, k.patch, why = self._extract(ans.text, st.by_id(k.parent).code)
            k.answer = ans.text
            if (self.cfg.quality or self.cfg.small) and (idea := prompts.idea_line(ans.text)):
                k.info["idea"] = idea
            k.model, k.tokens, k.gen_seconds = ans.model, ans.tokens, ans.seconds
            k.reason = why
            st.ledger.llm_calls += 1
            st.ledger.tokens += ans.tokens
            st.ledger.gen_seconds += ans.seconds
        return kids

    def _extract(self, text: str, parent_code: str):
        """prompts.extract, against the parent's editable view for a framed problem (then spliced back whole)."""
        if self.view is None:
            return prompts.extract(text, parent_code)
        code, patch, why = prompts.extract(text, self.view(parent_code), entry=self.problem.editable_entry)
        return (None if code is None else self.problem.program_from_view(code, parent_code)), patch, why

    def _extract_hook(self, text: str, parent_code: str, k: Child):
        """Hook mode: the answer's definition of k's hook spliced into the parent (its view, for a framed problem)."""
        hook = k.info["hook"]
        body = prompts.hook_code(text, hook)
        if body is None:
            return None, "diff", f"no definition of {hook}() in the answer (hook mode)"
        view = self.view(parent_code) if self.view is not None else parent_code
        sig = self.problem.editable_hooks(parent_code).get(hook, "")
        new, why, info = prompts.splice_function(view, body, hook, sig)
        k.info.update({key: v for key, v in info.items() if key != "hook"})
        if new is None:
            return None, "diff", why
        return (self.problem.program_from_view(new, parent_code) if self.view is not None else new), "diff", ""

    def node_check(self, st: RunState, kids: list[Child]) -> list[Child]:
        if self.cfg.tolerant_diff:
            for k in kids:
                if not k.info.get("hook"):                   # a hook answer is spliced, never a SEARCH/REPLACE diff
                    self._repair(st, k)
        check = getattr(self.problem, "check_program", None)        # a framed problem's immutability check
        if check is not None:
            for k in kids:
                if k.code is not None and not k.reason:
                    k.reason = check(k.code) or ""
        seen = {_code_key(p.code) for p in st.programs}
        for k in kids:
            if k.code is None:
                k.reason = k.reason or "no program in the answer"
            elif _code_key(k.code) in seen:
                same = self.cfg.quality and k.parent >= 0 and _code_key(k.code) == _code_key(st.by_id(k.parent).code)
                k.reason = UNCHANGED if same else "repeat of an earlier program"
            else:
                seen.add(_code_key(k.code))
        if self.novelty is not None:
            for i, why in self.novelty.check(st.programs, kids).items():
                kids[i].reason = why
        if self.cfg.max_graded:                      # exactly max_graded graded children (module docstring)
            left = self.cfg.max_graded - len(graded_children(st))
            for k in kids:
                if not k.reason:
                    if left > 0:
                        left -= 1
                    else:
                        k.reason = OVER_CAP
        return kids

    def _repair(self, st: RunState, k: Child) -> None:
        """tolerant_diff: an answer extract() could not use gets prompt.repair(); a diff that applied exactly is counted."""
        if k.code is not None:
            if k.patch == "diff":
                k.info.update(diff_match="exact")
            return
        if k.parent < 0 or not k.answer or k.reason not in ("diff did not apply", "no program in the answer"):
            return
        parent_code = st.by_id(k.parent).code
        if self.view is None:
            code, patch, why, paths = prompts.repair(k.answer, parent_code, self.cfg.fuzzy_threshold)
        else:
            code, patch, why, paths = prompts.repair(k.answer, self.view(parent_code), self.cfg.fuzzy_threshold,
                                                     entry=self.problem.editable_entry)
            code = None if code is None else self.problem.program_from_view(code, parent_code)
        if paths:
            k.info.update(edit_paths=paths)
        if code is not None:
            k.code, k.patch, k.reason = code, patch, ""
            if patch == "diff":                      # the loosest path any edit needed
                k.info.update(diff_match=max(paths, key=prompts.MATCH_PATHS.index))
            else:
                k.info.update(diff_match="fallback to the full program")
        elif why != "no program in the answer":
            k.reason, k.patch = why, patch

    def node_evaluate(self, st: RunState, kids: list[Child]) -> list[tuple[Child, object]]:
        todo = [k for k in kids if not k.reason]
        if self.cfg.graded:                    # every child on every case (fixed per-case seeds), all runs in one pool
            evals = self.grader.grade_all([k.code for k in todo], self.cfg.workers)
            by = dict(zip(map(id, todo), evals))
            return [(k, by.get(id(k))) for k in kids]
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
        if self.cfg.feedback and not self.cfg.graded:         # every child of the generation started from this score
            for k, _ in results:
                k.info.setdefault("start_value", st.best_value)
        noise = self.bench.noise if self.cfg.graded else 0.0  # graded: a win must clear the benchmark's noise floor
        for k, ev in results:
            p = self._record(st, k, ev)
            if learn is not None and k.model:
                won = p.valid and p.fitness > grading.comparable_fitness(st.by_id(k.parent)) + noise \
                    and not grading.identical_to_parent(p)
                learn(k.model, 1.0 if won else 0.0)
            rows.append((k.group, k.prompt, k.answer, p.fitness if p.valid else float("-inf")))
        trained = observe(rows) if observe is not None and rows else None
        # children carry the generation they were made in: count them before the counter moves on (the 15 Dec canary's
        # history said 0 valid children while 7 of 8 were valid)
        valid = [p for p in st.programs if p.generation == st.generation and p.valid and p.patch in ("full", "diff")]
        st.generation += 1
        st.history.append({"generation": st.generation, "best": st.best_value, "llm_calls": st.ledger.llm_calls,
                           "tokens": st.ledger.tokens, "eval_seconds": round(st.ledger.eval_seconds, 2),
                           "valid_children": len(valid), **({"train": trained} if trained else {})})
        if self.cfg.graded:
            made = [p for p in st.programs if p.generation == st.generation - 1 and p.patch in ("full", "diff")]
            st.history[-1]["grade"] = grading.generation_stats(st, made, self.bench.noise)
        if self.cfg.quality:
            self._quality_row(st)
        return st

    def _quality_row(self, st: RunState) -> None:
        made = [p for p in st.programs if p.generation == st.generation - 1 and p.patch in ("full", "diff")]
        row = st.history[-1]
        row["near_duplicates"] = sum(p.reason.startswith("near-duplicate") for p in made)
        paths: dict = {}
        for p in made:
            if "diff_match" in p.detail:
                paths[p.detail["diff_match"]] = paths.get(p.detail["diff_match"], 0) + 1
        row["diff_match"] = paths
        toks = [p.detail["prompt_tokens"] for p in made if "prompt_tokens" in p.detail]
        if toks:
            row["prompt_tokens"] = {"max": max(toks), "mean": round(sum(toks) / len(toks))}
        if self.cfg.meta_every and st.generation % self.cfg.meta_every == 0:
            row["meta"] = feedback_.lineage_notes(st)

    def node_promote(self, st: RunState) -> RunState:
        """Re-run the generation's most promising children with the long budget (promote_s), from the best construction
        so far. Most promising: valid, the largest fitness gain over the parent. Off when promote_k is 0.
        Graded mode: the children with the highest grades, on the target instance, from Benchmark.promote_start (the best
        construction, or from scratch for 6.60p); a promoted copy keeps its child's grade as fitness (the archive stays in
        grade units) and its target-instance result goes to the record track and its detail."""
        if self.cfg.promote_k:
            self._promote(st)
        if self.cfg.refine_k:
            self._refine(st)
        return st

    def _promote(self, st: RunState) -> None:
        made = st.generation - 1                               # node_archive has moved the counter on
        kids = [p for p in st.programs if p.generation == made and p.valid and p.patch in ("full", "diff")]
        if self.cfg.graded:
            kids.sort(key=lambda p: (-p.fitness, p.id))
        else:
            kids.sort(key=lambda p: (-(p.fitness - grading.comparable_fitness(st.by_id(p.parent))), p.id))
        top = kids[: self.cfg.promote_k]
        if not top:
            return
        if self.promoter is None:
            self.promoter = Evaluator(self.problem, runner=getattr(self.evaluator, "runner", None),
                                      budget_s=self.cfg.promote_s, smoke_s=self.cfg.smoke_s)
        start, before = st.best_construction, st.best_value
        if self.cfg.graded:
            start = self.bench.promote_start(start)
        seeds = [self.rng.randrange(2**31) for _ in top]
        with ThreadPoolExecutor(max(1, min(self.cfg.workers, len(top)))) as ex:
            evals = list(ex.map(lambda ps: self.promoter(ps[0].code, start, ps[1]), zip(top, seeds)))
        rows = []
        for p, ev in zip(top, evals):
            q = self._record(st, Child(p.island, p.id, code=p.code, model=p.model), ev, patch="promoted")
            q.generation = made
            value = q.detail.get("target_value", q.value) if self.cfg.graded else q.value
            rows.append({"program": q.id, "child": p.id, "model": p.model, "value": value,
                         "valid": bool(ev.score.valid) if self.cfg.graded else q.valid,
                         "seconds": round(q.eval_seconds, 2), **({"grade": p.fitness} if self.cfg.graded else {})})
        st.history[-1].update(best=st.best_value, best_before_promote=before, promoted=rows,
                              eval_seconds=round(st.ledger.eval_seconds, 2))

    def _refine(self, st: RunState) -> None:
        """Hybrid-aware promotion: the refine_k best valid children of this generation (by fitness: the grade in graded
        mode; distinct families, never one behaviourally identical to its parent nor one already refined) get the
        problem's classical refinement (problem.refine: deterministic, budgeted in iterations) from the construction
        their evaluation produced on the target instance. Each is recorded as a refined copy (patch "promoted", parent:
        the child) whose fitness is the refined exact value's fitness, whose value stays the child's (grade units, so
        prompts and parent comparisons are unchanged) and whose detail has refined_value and unrefined_fitness; the child
        gets refined_value / refined_fitness / refined_program in its detail; the refined construction joins the record
        track; the history row gets "refined" (and best_before_refine)."""
        made = st.generation - 1
        targets, self._targets = self._targets, {}
        kids = [p for p in st.programs if p.generation == made and p.valid and p.patch in ("full", "diff")
                and p.id in targets and not grading.identical_to_parent(p)]
        kids.sort(key=lambda p: (-p.fitness, p.id))
        top, seen = [], set()
        for p in kids:
            key = _code_key(p.code)
            if key in seen or key in self._refined_codes:
                continue
            seen.add(key)
            top.append(p)
            if len(top) == self.cfg.refine_k:
                break
        if not top:
            return
        before, rows, spent = st.best_value, [], 0.0
        for p in top:
            self._refined_codes.add(_code_key(p.code))
            t0 = time.time()
            try:
                res = self.problem.refine(targets[p.id], n=self.cfg.refine_n, iters=self.cfg.refine_iters,
                                          cycles=self.cfg.refine_cycles)
            except Exception as e:                            # noqa: BLE001  a refinement must never end the run
                res, why = None, f"{type(e).__name__}: {e}"[:160]
            else:
                why = "the refinement returned no valid construction"
            secs = time.time() - t0
            spent += secs
            if res is None:
                p.detail["refine_failed"] = why
                rows.append({"child": p.id, "valid": False, "reason": why, "seconds": round(secs, 2)})
                continue
            fit = self.problem.fitness(Score(True, res["value"]))
            info = {"refined_value": res["value"], "refined_certified": res["certified"],
                    "refined_from": res["from_value"], "refined_start": res["start_value"], "refined_n": res["n"],
                    "refine_iters": res["iters"], "refine_cycles": res["cycles"],
                    "refine_lbfgs_steps": res["lbfgs_steps"], "refine_seconds": round(secs, 2),
                    **({"refine_time_capped": 1} if res.get("time_capped") else {})}
            q = Program(len(st.programs), p.code, p.island, p.id, made, fitness=fit, value=p.value, stage=p.stage,
                        model=p.model, patch="promoted", eval_seconds=secs,
                        detail={**p.detail, **info, grading.REFINED_KEY: p.fitness, "refined": 1})
            st.programs.append(q)
            p.detail.update(info, refined_fitness=fit, refined_program=q.id)
            if self.problem.better(res["value"], st.best_value):
                st.best_value, st.best_construction, st.best_program = res["value"], list(res["heights"]), q.id
            rows.append({"program": q.id, "child": p.id, "model": p.model, "fitness_before": p.fitness,
                         "from_value": res["from_value"], "refined_value": res["value"], "n": res["n"], "valid": True,
                         "seconds": round(secs, 2)})
        st.history[-1].update(best=st.best_value, best_before_refine=before, refined=rows,
                              refine_seconds=round(spent, 2))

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
        full = self.cfg.max_graded and len(graded_children(st)) >= self.cfg.max_graded
        return st.generation >= self.cfg.generations or bool(capped) or bool(late) or bool(full) or self.plateaued(st)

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
        return self.node_reset(self.node_reflect(self.node_promote(st)))

    def run(self, st: RunState | None = None, save_to=None, log=print) -> RunState:
        st = st or self.init()
        while not self.done(st):
            st = self.generation(st)
            if save_to:
                st.save(save_to)
            broken = environment_broken(st)
            if broken:
                raise RuntimeError(f"stopping: the last {ENV_FAIL_RUN} programs all failed with {broken!r}, an environment "
                                   "error, not a property of the programs (e.g. a package deleted under a running job)")
            log(f"[discovery] generation {st.generation}: best {st.best_value:.6g}, "
                f"{st.ledger.llm_calls} LLM calls, {st.ledger.eval_seconds:.0f} s of evaluation")
        return st

    # ------------------------------------------------------------------ bookkeeping
    def _record(self, st: RunState, k: Child, ev=None, patch: str | None = None) -> Program:
        patch = patch or k.patch
        before = st.best_value
        p = Program(len(st.programs), k.code or "", k.island, None if k.parent < 0 else k.parent, st.generation,
                    model=k.model, patch=patch, tokens=k.tokens, gen_seconds=k.gen_seconds, reason=k.reason)
        if k.parent >= 0 and patch != "promoted":           # a promotion re-runs its child: it is not an offspring
            st.by_id(k.parent).children += 1
        if ev is None and patch == "seed":
            ev = (self._graded_seed(p.code) if self.cfg.graded
                  else self.evaluator(p.code, st.best_construction, self.cfg.seed))
        if self.cfg.graded and ev is not None:
            self._record_graded(st, k, p, ev, patch)
        elif ev is not None:
            st.ledger.evaluations += 1
            st.ledger.eval_seconds += ev.seconds
            p.stage, p.eval_seconds, p.detail = ev.stage, ev.seconds, dict(ev.score.detail)
            if self.cfg.feedback:
                diag = feedback_.diagnose(self.problem, ev.construction) if ev.score.valid else ""
                note, full_s = getattr(ev, "note", ""), getattr(ev, "full_seconds", 0.0)
                p.detail.update({k: v for k, v in (("diagnostics", diag), ("note", note), ("full_seconds", full_s)) if v})
                k.info.setdefault("start_value", before)
            if ev.score.valid:
                p.value, p.fitness = ev.score.value, self.problem.fitness(ev.score)
                if self.cfg.refine_k and patch in ("full", "diff") and ev.construction is not None:
                    self._targets[p.id] = ev.construction
                if self.problem.better(ev.score.value, st.best_value):
                    st.best_value, st.best_construction, st.best_program = ev.score.value, ev.construction, p.id
            else:
                p.reason = ev.score.reason
        if k.info:
            p.detail.update(k.info)
        if p.reason:
            st.ledger.fail(p.reason)
        st.programs.append(p)
        return p

    def _graded_seed(self, code: str) -> GradedEvaluation:
        if code not in self._seed_grades:
            self._seed_grades[code] = self.grader(code, self.cfg.workers)
        return self._seed_grades[code]

    def _record_graded(self, st: RunState, k: Child, p: Program, ev, patch: str) -> None:
        """Graded mode: fitness and value are the grade (a promoted copy keeps its child's); the record track takes any
        target-instance construction better than the best."""
        st.ledger.evaluations += len(getattr(ev, "cases", ())) or 1
        st.ledger.eval_seconds += ev.seconds
        p.stage, p.eval_seconds = ev.stage, ev.seconds
        if patch == "promoted":                                # ev: one plain run on the target instance
            child = st.by_id(k.parent)
            p.detail = {**child.detail, "target_value": ev.score.value if ev.score.valid else float("nan"),
                        "promoted_stage": ev.stage, **({"target_reason": ev.score.reason} if not ev.score.valid else {})}
            p.value, p.fitness = child.value, child.fitness
            target, tvalue = (ev.construction, ev.score.value) if ev.score.valid else (None, float("nan"))
        else:
            p.detail = dict(ev.score.detail)
            if ev.score.valid:
                p.value = p.fitness = ev.score.value
                if st.seed_grade == st.seed_grade:
                    p.detail["gain_over_seed"] = p.fitness - st.seed_grade
                par = st.by_id(k.parent) if k.parent >= 0 else None
                if par is not None and par.valid and p.fitness == grading.comparable_fitness(par):  # bit-identical
                    p.detail["behaviour"] = grading.IDENTICAL
            else:
                p.reason = ev.score.reason
            target, tvalue = ev.construction, ev.target_value
            if self.cfg.refine_k and patch in ("full", "diff") and ev.score.valid and target is not None:
                self._targets[p.id] = target
            if self.cfg.feedback and ev.note:
                p.detail["note"] = "per case: " + ev.note
        if target is not None and self.problem.better(tvalue, st.best_value):
            st.best_value, st.best_construction, st.best_program = tvalue, target, p.id


__all__ = ["Loop", "LoopConfig", "Child", "IDENTITY", "refined_note", "SELECTIONS", "INSPIRATION_MODES", "load_construction", "ModelUnavailable", "UNCHANGED",
           "tried_lines", "graded_children", "OVER_CAP"]
