"""One CAC run: wake (solve at the frontier) -> sleep (mine, admit) -> sealed evaluation, for N cycles.

Arms (same backend, same task streams):
    cac           mine abstractions, admit only those that pass the admission test
    exemplars     no abstraction: retrieve the latest verified solutions as examples (Voyager-style memory)
    everything    mine abstractions and admit all that are safe (no extension or use test)
    matched       no library and no exemplars, but COMPUTE-MATCHED to cac: each cycle it may spend the tokens cac
                  spent on mining and admission as extra samples on the sealed tasks (Berlot-Attwell et al.
                  2024 found library gains vanish under compute matching; this arm tests exactly that)
Every cycle also records a reuse audit: the share of solved sealed tasks whose solution calls a library helper.
Streams use disjoint seeds: training (wake), validation (admission), sealed (evaluation only), and a frontier
probe (evaluation only, open-ended runs).

Unboundedness (research/LEADS.md, "Sweep 4"): every cycle feeds the UnboundednessMeter from quantities the
loop cannot talk up: verified information (surprisal of executor-verified solves), compute (tokens), the
sealed score, and the depth-cost slope. The run also tracks REACH, the deepest depth mastered without gaps,
and whether it is still rising in the second half. A bounded world or a depth ceiling shows up as a reach
that stops; an open-ended run (`open_ended` in presets.configure) removes both ceilings.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..autonomy.meter import UnboundednessMeter
from .abstraction import AdmissionTest, Miner
from .backends import make_backend
from .dsl import TaskGenerator
from .library import Entry, Library
from .metrics import _ols, cost_slope, elasticity, non_saturation
from .sandbox import Executor
from .solver import Solver

ARMS = ("cac", "exemplars", "everything", "matched", "frozen")
# frozen: the learning-off control (8 Dec). Compute-matched to cac like `matched`, no library, and the search
# policy never learns from the system's own verified programs (no record, no refit): what the same compute
# buys with no self-improvement at all. cac - matched is the library's value; matched - frozen is what the
# self-distilled search policy learns; cac - frozen is all of it. The curriculum still adapts (task choice).
MATCHED = ("matched", "frozen")


@dataclass
class Config:
    backend: str = "scripted"
    model: str | None = None
    cycles: int = 20
    train_per_cycle: int = 24
    validation_per_cycle: int = 8
    sealed_per_cycle: int = 10
    sealed_depths: tuple = (2, 3, 4, 5)
    samples: int = 8
    admission_samples: int = 4
    max_tokens: int = 384
    temperature: float = 0.8
    library_max: int = 64
    oracle_window: int = 0              # DIAGNOSTIC ONLY: > 0 hands the library the world's true routines of the last
                                        # this-many cycles of growth, read off the generator (LEADS.md, "oracle")
    band: tuple = (0.1, 0.6)            # frontier: depths solved this often are where learning happens
    max_match_factor: float = 8.0       # matched arm: at most this many times the normal sealed samples
    backend_kwargs: dict = field(default_factory=dict)
    grammar: str = "iid"                # "iid" = null stream; "latent" = structured; "growing" = Stage 1b
    alias_check: bool = False           # reject helpers that behave exactly like a primitive or an entry
    # CAC-R (research/archive/reports/CAC at scale.md), each backed by a measured simulator failure:
    amp_margin: int = 1                 # C1 reach: wake solves with amp_margin x samples (charged in tokens)
    mine_k: int = 3                     # C4 absorption capacity: candidates proposed per cycle
    mine_window: int = 12               # C3 tracking: mine only the most recent verified solutions ...
    mine_hard_won: bool = False         # ... ranked hard-won first (more samples needed, newly reached depth)
    structure_gate: bool = False        # channel selection: mine only if verified solutions are compressible
    # The leads that survived their compute-matched controls (research/LEADS.md):
    search_channel: bool = False        # symbolic search with the self-distilled policy before the LLM
    search_depth: int = 4               # amplification margin: beyond the deployed solver's reach
    search_budget: int = 600            # symbol evaluations per task
    search_window: int = 30             # tracking: the policy is refit on the last N certified programs (0 = all)
    search_decay: float = 0.0           # smooth tracking: weight a certified program by decay**(programs since); 0 = off
    # The symbolic library (9 Dec, symbolic.py): mine the search's certified programs, admit by the search
    symbolic_mining: bool = False
    symbolic_window: int = 60           # the most recent certified programs mined each cycle
    macro_max_len: int = 12             # longest chunk mined (macros of any length reach the search)
    symbolic_validation: int = 16       # validation tasks the search judges candidates on
    # Attacking absorption (9 Dec): the library absorbed 11 of 230 world routines in replay; 144 were longer than
    # macro_max_len and could never be one macro, and no macro was ever built from other macros
    hier_mining: bool = False           # also mine in token space: macros composed of macros (up to hier_max_steps)
    hier_max_steps: int = 32
    # Routines with parameters (14 Dec; symbolic.mine_templates): chunks whose constants vary across certified programs become
    # one template with holes, admitted by the same search test as a macro. Off by default: every earlier study is unchanged.
    templates: bool = False
    template_k: int = 4                 # templates mined per sleep
    template_max_inst: int = 15         # filled-in versions one template may add to the search
    template_min_support: int = 3       # certified programs a template must shorten
    # amplification margin for the search channel: wake search at this multiple of the budget (sealed and probe
    # stay at 1x). amp_margin only multiplies LLM samples; in replay a 4x wake search took late reach 6.5 -> 9.4.
    search_wake_mult: int = 1
    # the self-distilled search policy (a surviving lead): refit on the system's own certified programs every
    # cycle. False keeps it uniform, for the leave-one-out test (scripts/run/ablate_leads.py); `frozen` also drops it.
    search_learn: bool = True
    resolve_failed: bool = False        # after sleep, retry the cycle's failed training tasks with the new library
    resolve_budget_mult: int = 4        # ... at this multiple of the search budget (frontier-targeted amplification:
                                        # at 1x no retry in 28 succeeded; replay, 9 Dec)
    mdl_admission: bool = False         # also admit what compresses held-out programs (replay: crowded the search)
    # Learning from failures (9 Dec, conditioned.py): a task-conditioned policy trained on hindsight relabels of
    # failed training searches, certified programs and dreams
    conditioned_policy: bool = False
    # Policy-pruned expansion (conditioned.TopKSearch): apply only the search_topk cheapest symbols at a node, so a bigger
    # library does not make every expansion dearer; the ranking costs search_topk_fee evaluations per symbol. 0 = all.
    search_topk: int = 0
    search_topk_fee: float = 0.1
    # Prefix-closed application (13 Dec): applying a macro also tests every prefix of it against the goal. The states are
    # computed on the way, so it costs no evaluation. A task is cut at its depth, so most end part-way through a routine.
    # Needs search_topk > 0 (it lives in TopKSearch).
    search_prefix: bool = False
    # Finish a routine with one step (13 Dec, conditioned.TopKSearch._finish): the child of a macro is also tried against
    # every primitive, charged at a 1/E share of an application each, so a task one step past a routine costs about n x 7
    # evaluations in a library of n macros instead of growing with n squared. Needs search_topk > 0.
    search_finish: bool = False
    # Newest first (13 Dec): the symbols the policy has no data on (most macros) are applied newest first, not oldest first. With
    # `search_finish` a library of n macros costs 7 n evaluations to scan; the routine a task extends is usually the newest. Needs topk.
    search_newest_first: bool = False
    # Anchored mining (13 Dec, symbolic.mine_anchored): propose chunks that start where a program starts (or where a known macro
    # ends) and stop where the continuations scatter, instead of the substrings that save the most description length.
    # Token-space mining keeps only candidates whose parts stick together (symbolic.mine_token_chunks, assoc): lift >= this; 0 = off
    hier_assoc: float = 0.0
    anchored_mining: bool = False
    mine_min_count: int = 3             # anchored mining: programs a boundary needs behind it
    # Composition mining (13 Dec, symbolic.mine_compositions): candidates a + b of macros the library has (a among the
    # `compose_recent` newest), tried on the training tasks the search failed on, prefix-closed. A routine of the world is a
    # + b of older ones, so what the system cannot write yet is often a composition of what it can. The tests are charged
    # to the arm's evaluations.
    compose_mining: bool = False
    # DIAGNOSTIC ONLY (13 Dec): the miner is perfect. Each sleep the world's true routines born in the last
    # `oracle_propose` cycles that the library lacks are put to the loop's own admission as candidates (not added: the
    # gate decides), and what that costs is not charged. oracle_window hands the library the answer; this hands the
    # MINER the answer and leaves admission, retention and the search as they are: the ceiling of any miner.
    oracle_propose: int = 0
    # Mining over programs in a canonical form (13 Dec, symbolic.normalize_program): the program the search returns is the
    # first it met, one of the orderings that compute the same function, so n-gram support is split over equivalents.
    normalize_programs: bool = False
    compose_recent: int = 6
    compose_hits: int = 2
    # The LLM composes the DSL's primitives (defined helpers in its prompt) instead of writing raw Python
    llm_primitives: bool = False
    # Open-ended runs (the unboundedness test): no built-in ceiling, and a sealed probe that follows the frontier
    max_depth: int = 8                  # curriculum ceiling. Stage 1 keeps 8; open-ended runs raise it
    frontier_probe: int = 0             # fresh sealed tasks per cycle at the reach and just beyond (evaluation only)
    # Honest depth (9 Dec): a task of depth d is accepted only if no shorter program computes the same function,
    # checked exactly up to `depth_cap` steps (dsl.TaskGenerator, depth.FunctionTable). Off in Stage 1.
    irreducible: bool = False
    depth_cap: int = 4
    # examples shown per task (8 hidden tests always). Stage 1 keeps 4; open-ended runs show 8: the pre-registered
    # response to a failed 4B gate is to recalibrate the task suite, and with 4 examples 3-20% of tasks are fit by a
    # shorter, wrong program, so not even a perfect solver can be sure of the rule
    n_examples: int = 4
    # Generations (expert iteration, 12 Dec): a run starts its growing world this many growth steps in, so
    # generation g continues the world where generation g-1's run ended (a run of C cycles grows it C - 1 times).
    world_offset: int = 0
    # Routines the growing world adds per cycle (the default, 2, is what every study so far used). Fewer is a slower
    # world: the diagnosis of 12 Dec asks whether the plateau is the world outrunning what the library absorbs.
    world_grow: int = 2
    # The whole-routine world (13 Dec, dsl.TaskGenerator(whole=True); research/UNBOUNDED.md): a task is a concatenation of
    # complete routines, never one cut part-way. False (the default) is the cut world every earlier study used.
    world_whole: bool = False
    # The ladder world (13 Dec, grammar="ladder"): this many fixed hidden programs, a task being the first `depth` steps of
    # one. Nothing grows, so the depth the learner can reach is limited only by what it learns.
    ladder_width: int = 1
    ladder_len: int = 0                 # steps in each lineage (0 = the default, 96); a seed that cannot build that many raises
    # Retirement (13 Dec; research/UNBOUNDED.md sections 13 and 14). A macro the search no longer uses is one more application at every
    # node it expands, and the best-first order tries the hierarchy cheapest-first, so the evaluations a frontier task needs
    # grow with the square of the library: at depth 52 with 27 macros, 25 of them unused for 20 cycles, 35 evaluations with the
    # newest alone and over 2,400 with all of them. A macro that no certified training program has used for `retire_after`
    # cycles leaves the library, and so the search. 0 (the default) never retires: every study before 13 Dec.
    retire_after: int = 0
    # The price of retiring is what the system can no longer solve. Every `audit_every` cycles (and at the last one),
    # `audit_per` fresh tasks at each of up to 16 depths spread over 1..reach are solved with the library as it stands.
    # Evaluation only: never trained on, and its evaluations are not charged to the run. 0 = off.
    audit_every: int = 0
    audit_per: int = 2
    # Keeping the picture of what is mastered current (12 Dec diagnosis). The curriculum trains at the first depth
    # below the band's top and the one under it, so the rate of every shallower depth only gets older: when the world
    # moves, `reach` keeps reporting depths the system can no longer solve, and cycles go to training there at ~0
    # solved (nothing certified, nothing to learn from) until the sweep walks down a level a cycle.
    #   refresh      attempts a cycle (of train_per_cycle) re-testing the refresh // 2 depths just below the
    #                frontier, two attempts each. 0 (the default) is the curriculum of every study so far.
    #   rate_window  attempts at a depth the solve rate is taken over (the default 20 is the old, fixed value)
    refresh: int = 0
    rate_window: int = 20


class CACRun:
    def __init__(self, cfg: Config, arm: str, seed: int, out_dir: str | Path, backend=None,
                 match_to: dict | None = None):
        """match_to: for the matched arm, the finished cac record of the same seed (its per-cycle token spend)."""
        assert arm in ARMS, arm
        self.cfg, self.arm, self.seed = cfg, arm, seed
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.backend = backend or make_backend(cfg.backend, cfg.model, **cfg.backend_kwargs)
        self.executor = Executor()
        reveal = cfg.backend == "scripted"
        self.solver = Solver(self.backend, self.executor, cfg.samples, cfg.max_tokens, cfg.temperature, reveal,
                             primitives=cfg.llm_primitives)
        self.miner = Miner(self.backend, k=cfg.mine_k)
        fp = None
        if cfg.alias_check:
            from .equivalence import BehaviouralFingerprint
            fp = BehaviouralFingerprint(self.executor)
        self.admission = AdmissionTest(self.solver, self.executor, samples=cfg.admission_samples, fingerprint=fp)
        self.library = Library(cfg.library_max)
        # one hidden grammar per seed, shared by the train, validation and sealed streams
        world = {"grammar": cfg.grammar, "grammar_seed": seed, "irreducible": cfg.irreducible,
                 "depth_cap": cfg.depth_cap}
        if cfg.world_whole:     # only when set, so every earlier world is built exactly as before
            world["whole"] = True
        if cfg.grammar == "ladder":
            world["ladder_width"] = cfg.ladder_width
            if cfg.ladder_len:      # only when set, so the default world is built exactly as before
                world["ladder_len"] = cfg.ladder_len
        if cfg.n_examples != 4:   # only when set (Config.n_examples), so every earlier world is built exactly as before
            world["n_examples"] = cfg.n_examples
        self.train = TaskGenerator(1000 * seed + 1, **world)
        self.valid = TaskGenerator(1000 * seed + 2, **world)
        self.sealed = TaskGenerator(1000 * seed + 3, **world)
        # its own stream, so adding the probe never changes which sealed tasks Stage 1 sees
        self.probe = TaskGenerator(1000 * seed + 4, **world)
        self.audit = TaskGenerator(1000 * seed + 5, **world) if cfg.audit_every else None
        self._last_used: dict[str, int] = {}     # macro -> the last cycle a certified training program used it
        self._cycle_now = 0
        if cfg.grammar == "growing":
            for _ in range(cfg.world_offset):
                for gen in (self.train, self.valid, self.sealed, self.probe):
                    gen.grow(cfg.world_grow)
        self.meter = UnboundednessMeter()
        self.channel = None
        if cfg.search_channel:
            from .search_channel import SearchChannel
            self.channel = SearchChannel(cfg.search_depth, cfg.search_budget, cfg.search_window,
                                         conditioned=cfg.conditioned_policy, seed=seed, decay=cfg.search_decay,
                                         topk=cfg.search_topk, topk_fee=cfg.search_topk_fee, prefix=cfg.search_prefix,
                                         finish=cfg.search_finish, newest_first=cfg.search_newest_first)
            if fp is None:
                from .equivalence import BehaviouralFingerprint
                fp = BehaviouralFingerprint(self.executor)
            self._fp = fp
        self._table = None
        if self.channel is not None:   # behaviour -> shortest chunk, for helpers of any length (max_chunk was 2)
            from .depth import table
            self._table = table(cfg.depth_cap if cfg.irreducible else 4)
        self.sym_admission = None
        if cfg.symbolic_mining and self.channel is not None:
            from .symbolic import SearchAdmission
            self.sym_admission = SearchAdmission(self.channel)
        self.rates: dict[int, list[int]] = {}
        self._best_reach, self._best_rate = 0, {}   # for the meter's novel information (frontier progress only)
        self.corpus: list[str] = []
        self.corpus_meta: list[dict] = []   # per verified solution: cycle, samples needed, depth, hidden steps
        # verified TRAINING solves with their task's examples: the corpus expert iteration compiles into the
        # weights (expert.py, scripts/run/run_compile.py). Sealed and probe solves never enter it.
        self.verified: list[dict] = []
        self.sealed_costs: list[float] = []
        self.cycles: list[dict] = []
        self.match_to = match_to
        if arm in MATCHED and match_to is None:
            raise ValueError(f"the {arm} arm needs the finished cac run of the same seed (run cac first)")

    # ------------------------------------------------------------------ curriculum
    def _rate(self) -> dict[int, float]:
        w = self.cfg.rate_window
        return {d: sum(v[-w:]) / len(v[-w:]) for d, v in self.rates.items() if v}

    def frontier_depths(self) -> list[int]:
        lo, hi = self.cfg.band
        rate = self._rate()
        in_band = [d for d, r in rate.items() if lo <= r <= hi]
        top = self.cfg.max_depth
        nxt = min([d for d in range(1, top + 1) if rate.get(d, 0.0) < hi], default=top)
        pool = sorted(set(in_band + [nxt, max(1, nxt - 1)]))
        k = self.cfg.refresh
        below = [d for d in range(nxt - 2, nxt - 2 - max(1, k // 2), -1) if d >= 1]
        if k and below:
            return ([pool[i % len(pool)] for i in range(self.cfg.train_per_cycle - k)]
                    + [below[i % len(below)] for i in range(k)])
        return [pool[i % len(pool)] for i in range(self.cfg.train_per_cycle)]

    def reach(self) -> int:
        """The deepest depth d such that every depth 1..d is solved at the top of the band (recent, verified
        training attempts). Unlike the sealed score, it has no ceiling of its own except `max_depth`."""
        rate, d = self._rate(), 0
        while rate.get(d + 1, 0.0) >= self.cfg.band[1] and len(self.rates.get(d + 1, ())) >= 5:
            d += 1
        return d

    def _exemplars(self) -> list[str]:
        return self.corpus[-3:] if self.arm == "exemplars" else []

    _search_hits = 0

    def _search(self, task, learn: bool = True, budget: int | None = None):
        """The symbolic search channel: a verified hit costs symbol evaluations, not LLM tokens. Only training
        hits (`learn`) join the programs the policy is refit on: sealed and probe tasks are evaluation only."""
        if self.channel is None:
            return None
        from .solver import Attempt
        prog = self.channel.solve(task, budget, learn=learn)
        if prog is None:
            return None
        code = self.channel.code(prog)
        if not self.executor.verify(code, task.examples + task.tests).ok:
            return None   # fits the examples only: never certified without the full check
        if learn:
            self.channel.record(prog, task)
        self._search_hits += 1
        used = self.channel.used(prog)   # the reuse audit counts helpers the search used, not only the LLM's
        for n in used:
            if n in self.library.entries:
                self.library.entries[n].uses += 1
            if learn:       # a training hit keeps a macro alive; an evaluation hit (sealed, probe, audit) never does
                self._last_used[n] = self._cycle_now
        return Attempt(True, 0, 0, code, used, tuple(str(st) for st in self.channel.steps_of(prog)))

    def _resolve(self, c: int, failed) -> int:
        """Frontier re-solve (Config.resolve_failed): retry this cycle's failed TRAINING tasks with the search, after
        sleep, at `resolve_budget_mult` times the budget: amplification spent only where the frontier failed. A solve
        is certified like any other and joins the corpus the next sleep mines, so the structure of a failed frontier
        task can be absorbed without waiting for luck. Solve rates (and so reach) still count only the first
        attempt; the evaluations are charged to the run's compute."""
        if not (self.cfg.resolve_failed and self.channel is not None and self.arm != "frozen"):
            return 0
        n = 0
        budget = self.cfg.search_budget * max(1, self.cfg.resolve_budget_mult)
        for task in failed:
            at = self._search(task, learn=True, budget=budget)
            if at is None:
                continue
            n += 1
            self.corpus.append(at.code)
            self.corpus_meta.append({"cycle": c, "samples": 1, "depth": task.depth,
                                     "steps": tuple(str(s) for s in task.steps)})
            self.verified.append({"cycle": c, "depth": task.depth, "samples": 1, "examples": task.examples,
                                  "code": at.code, "program": list(at.program), "source": "symbolic"})
        return n

    def _chunk_of_helper(self, name: str, src: str):
        """The shortest step chunk an admitted helper computes, of any length up to the depth table's (it was
        at most 2 steps: equivalence.BehaviouralFingerprint's max_chunk), so the search can use it as a macro."""
        if self._table is None:
            return None
        outs = self.executor.run(f"{self.admission.standalone(src)}\ndef solve(xs):\n    return {name}(xs)\n",
                                 [list(x) for x in self._table.inputs])
        if outs is None or any(isinstance(o, dict) for o in outs):
            return None
        return self._table.chunk_for_outputs(outs)

    def _oracle_sync(self, c: int) -> None:
        """DIAGNOSTIC ONLY (Config.oracle_window): the library holds, besides what the loop admitted, a macro for each of
        the world's true routines born in the last `oracle_window` cycles of growth, taken from the generator and
        dropped once they age out. It is what perfect discovery of the world's recent structure would hand the same
        search and policy: an upper bound on that lever, never a candidate system."""
        from .symbolic import macro_code, macro_name
        ch = self.channel
        want = {macro_name(r): tuple(r) for r in self.train.routines[-self.cfg.oracle_window * self.cfg.world_grow:]}
        for name in [n for n, e in self.library.entries.items() if e.evidence.get("oracle") and n not in want]:
            self.library.remove(name, c)
            ch.remove_macro(name)
        for name, chunk in want.items():
            if name not in self.library.entries:
                self.library.add(Entry(name, macro_code(name, chunk), c,
                                       {"oracle": True, "chunk": [str(x) for x in chunk]}))
                ch.add_macro(name, chunk)

    def _symbolic_sleep(self, c: int, validation) -> tuple[int, list, int]:
        """Mine the search's certified programs (symbolic.mine_chunks) and admit by the search (cac) or admit
        all (everything). Returns (admitted, decisions, symbol evaluations spent on admission)."""
        from .symbolic import (expand, heldout_gain, macro_code, macro_name, mine_anchored, mine_chunks,
                               mine_token_chunks, normalize_program)
        ch = self.channel
        recent = ch.certified[-self.cfg.symbolic_window:]
        progs = [expand(p, ch.bodies) for p in recent]
        if self.cfg.normalize_programs and self._table is not None:
            progs = [normalize_program(p, self._table) for p in progs]
        mined, heldout = progs[-2::-2], progs[::-1][::2]   # interleaved halves: mine one, judge on the other
        known = [m.body for m in ch.macros.values()]
        if self.cfg.anchored_mining:
            chunks = mine_anchored(progs, k=self.cfg.mine_k, max_len=self.cfg.hier_max_steps, known=known,
                                   table=self._table, min_count=self.cfg.mine_min_count)
        else:
            chunks = mine_chunks(mined, k=self.cfg.mine_k, max_len=self.cfg.macro_max_len, known=known,
                                 table=self._table)
        if self.cfg.hier_mining:   # compositions of macros: absorption of concepts of any depth
            token_progs = list(recent)[-2::-2]
            if self.cfg.search_prefix:
                # `b~j` is a task cut j steps into the macro b: the evidence is for b whole (the world composes whole
                # routines: a new one is a + b), so count the pair (a, b) whatever j was, not (a, b~5) and (a, b~7)
                from .search_channel import base_name
                token_progs = [tuple(base_name(t) for t in p) for p in token_progs]
            for chunk in mine_token_chunks(token_progs, ch.bodies, k=self.cfg.mine_k, max_steps=self.cfg.hier_max_steps,
                                           known=known + chunks, table=self._table, assoc=self.cfg.hier_assoc):
                if chunk not in chunks:
                    chunks.append(chunk)
        evals0 = self.sym_admission.evals       # what this sleep spends, composition tests included
        if self.cfg.compose_mining and getattr(self, "_failed", None):
            from .symbolic import mine_compositions
            by_age = sorted(ch.macros.items(), key=lambda kv: -(self.library.entries[kv[0]].cycle
                                                                if kv[0] in self.library.entries else 0))
            by_age = [(n, m) for n, m in by_age if n not in ch.templates]     # templates have holes, not one body
            parents = [(n, m.body) for n, m in by_age[:self.cfg.compose_recent]]
            others = [(n, m.body) for n, m in ch.macros.items() if n not in ch.templates]
            extra, spent = mine_compositions([t.examples for t in self._failed], parents, others, k=self.cfg.mine_k,
                                             min_hits=self.cfg.compose_hits, known=known + chunks)
            self.sym_admission.evals += spent
            self._composition_evals = spent
            self._composed = [tuple(c) for c in extra]        # what the composition step put on the table (for the trace)
            chunks += [c for c in extra if c not in chunks]
        free = set()
        if self.cfg.oracle_propose > 0:
            for r in self.train.routines[-self.cfg.oracle_propose * self.cfg.world_grow:]:
                chunk = tuple(str(x) for x in r)
                if chunk not in chunks and macro_name(chunk) not in self.library.entries:
                    chunks.append(chunk)
                    free.add(chunk)
        admitted, decisions = 0, []
        spent_baseline = self.sym_admission.evals
        baseline = self.sym_admission.baseline(validation) if self.arm == "cac" and chunks else None
        if free and all(c in free for c in chunks):     # only the oracle's candidates: its baseline is not charged either
            self.sym_admission.evals = spent_baseline
        for chunk in chunks:
            name = macro_name(chunk)
            if name in self.library.entries:
                continue
            spent_before = self.sym_admission.evals
            if self.arm == "cac":
                d = self.sym_admission.decide(name, ch.make_symbol(name, chunk), validation, baseline,
                                              heldout_gain(chunk, heldout) if self.cfg.mdl_admission else 0.0)
                ok, reason, ev = d.admitted, d.reason, d.evidence
            else:
                ok, reason, ev = True, "admitted", {"source": "symbolic"}
            decisions.append({"name": name, "admitted": ok, "reason": reason, "chunk": list(chunk), **ev})
            if ok:
                self.library.add(Entry(name, macro_code(name, chunk), c, {**ev, "chunk": list(chunk)}))
                ch.add_macro(name, chunk)
                admitted += 1
                if self.arm == "cac":   # the next candidate must improve on the library including this one
                    baseline = self.sym_admission.baseline(validation)
            if chunk in free:           # a candidate the oracle proposed is not charged to the arm
                self.sym_admission.evals = spent_before
        if self.cfg.templates:
            a, more = self._admit_templates(c, mined, validation, baseline)
            admitted += a
            decisions += more
        for n in list(ch.macros):      # pruned library entries leave the search too
            if n not in self.library.entries:
                ch.remove_macro(n)
        return admitted, decisions, self.sym_admission.evals - evals0

    def _admit_templates(self, c: int, mined, validation, baseline) -> tuple[int, list]:
        """Routines with parameters (Config.templates): mine templates from the same certified programs as the macros and
        admit each by the same compute-matched search test, with all its filled-in versions as the candidate."""
        from .symbolic import mine_templates, template_code, template_instances, template_name
        ch, cfg = self.channel, self.cfg
        known = [tuple(m.body) for n, m in ch.macros.items() if n in ch.templates]
        patterns = mine_templates(mined, k=cfg.template_k, max_len=cfg.macro_max_len, max_inst=cfg.template_max_inst,
                                  min_support=cfg.template_min_support, known=known)
        if patterns and self.arm == "cac" and baseline is None:
            baseline = self.sym_admission.baseline(validation)
        admitted, decisions = 0, []
        for pattern in patterns:
            name = template_name(pattern)
            if name in self.library.entries:
                continue
            versions = [ch.make_symbol(f"{name}@{i}", chunk) for i, chunk in enumerate(template_instances(pattern))]
            if self.arm == "cac":
                d = self.sym_admission.decide(name, versions, validation, baseline)
                ok, reason, ev = d.admitted, d.reason, d.evidence
            else:
                ok, reason, ev = True, "admitted", {"source": "symbolic"}
            decisions.append({"name": name, "admitted": ok, "reason": reason, "template": list(pattern),
                              "versions": len(versions), **ev})
            if ok:
                self.library.add(Entry(name, template_code(name, pattern), c, {**ev, "template": list(pattern)}))
                ch.add_template(name, pattern)
                admitted += 1
                if self.arm == "cac":
                    baseline = self.sym_admission.baseline(validation)
        return admitted, decisions

    def _retire(self, c: int) -> list[str]:
        """Retire the macros no certified training program has used for `retire_after` cycles (Config.retire_after). A macro
        is as old as the cycle it was admitted until a program uses it. Its body stays in the channel's `bodies`, so the
        certified programs that name it can still be expanded and mined."""
        cfg, ch = self.cfg, self.channel
        if cfg.retire_after <= 0 or ch is None or self.arm == "frozen":
            return []
        gone = []
        for name in list(ch.macros):
            entry = self.library.entries.get(name)
            born = entry.cycle if entry is not None else c
            if c - max(born, self._last_used.get(name, born)) > cfg.retire_after:
                self.library.remove(name, c)
                ch.remove_macro(name)
                gone.append(name)
        return gone

    def _audit(self, reach: int) -> dict:
        """What the library as it stands still solves (Config.audit_every): fresh tasks at up to 16 depths spread over
        1..reach, solved at the normal budget and verified like any other. Not charged, not learnt from."""
        if self.audit is None or self.channel is None or reach < 1:
            return {}
        ch = self.channel
        n = min(16, reach)
        depths = sorted({max(1, round(1 + i * (reach - 1) / max(n - 1, 1))) for i in range(n)})
        evals, steps = ch.evals, ch.step_evals
        out: dict = {}
        for d in depths:
            for task in self.audit.batch([d] * self.cfg.audit_per):
                prog = ch.solve(task, None, learn=False)
                ok = prog is not None and self.executor.verify(ch.code(prog), task.examples + task.tests).ok
                s = out.setdefault(str(d), [0, 0])
                s[0], s[1] = s[0] + int(ok), s[1] + 1
        ch.evals, ch.step_evals = evals, steps
        return out

    def _attempts(self, tasks, samples: int, sequential: bool = False, learn: bool = True,
                  budget: int | None = None):
        """Yield (task, attempt) in task order. The symbolic channel goes first (it depends only on the policy
        refitted at cycle start); the remaining tasks go to the LLM as one batch, because their prompts share
        the same library and exemplars. `sequential` keeps the one-by-one path for the wake phase of the
        exemplars arm, whose prompt shows the latest solutions and so changes after every solved task."""
        tasks = list(tasks)
        if sequential:
            for task in tasks:
                yield task, (self._search(task, learn, budget) or
                             self.solver.attempt(task, self.library, self._exemplars(), samples=samples))
            return
        found = [self._search(t, learn, budget) for t in tasks]
        todo = [t for t, f in zip(tasks, found) if f is None]
        llm = iter(self.solver.attempt_many(todo, self.library, self._exemplars(), samples=samples))
        for task, f in zip(tasks, found):
            yield task, f if f is not None else next(llm)

    def _mining_pool(self) -> list[str]:
        """C3 tracking: the most recent verified solutions; optionally hard-won ones first (they carry the
        newest structure: the simulator found mining over all history never captures new concepts)."""
        idx = list(range(len(self.corpus)))[-self.cfg.mine_window:]
        if self.cfg.mine_hard_won:
            deepest = {}
            for m in self.corpus_meta[: len(self.corpus_meta) - len(idx)]:
                deepest[m["depth"]] = True
            idx.sort(key=lambda i: (-(self.corpus_meta[i]["depth"] not in deepest),
                                    -self.corpus_meta[i]["samples"], -i))
            idx = sorted(idx[: self.cfg.mine_window])
        return [self.corpus[i] for i in idx]

    def _structure_gate(self) -> dict:
        """Mine only where verified solutions are compressible beyond a shuffled null (CAC-R channel selection).
        Decided on the hidden step sequences of solved tasks (orchestrator-side; the solver never sees them)."""
        if not self.cfg.structure_gate or self.arm not in ("cac", "everything"):
            return {}
        progs = [m["steps"] for m in self.corpus_meta[-120:]]
        if len(progs) < 40:
            return {"mine": True, "reason": f"warm-up ({len(progs)} < 40 verified programs)"}
        from .dsl import PRIMITIVES, Step
        from .structure import StreamCompressibilityProbe
        vocab = {str(Step(op, k)) for op, (ks, _) in PRIMITIVES.items() for k in ks}
        if not hasattr(self, "_laws"):  # intrinsic channel: canonicalise first, so MDL sees structure, not spelling
            from .discovery import LawDiscovery
            self._laws = LawDiscovery(seed=self.seed).discover()
        from .discovery import canonicalise
        progs = [canonicalise(p, self._laws) for p in progs]
        r = StreamCompressibilityProbe(vocab, n_boot=200, seed=self.seed).decide(progs)
        return {"mine": r.mine, "ratio": round(r.ratio, 3), "null_ratio": round(r.null_ratio, 3),
                "lower": round(r.lower, 3)}

    # ------------------------------------------------------------------ one cycle
    def cycle(self, c: int) -> dict:
        self._cycle_now = c
        t0, tokens = time.time(), 0
        solved = 0
        rejected_before = dict(self.solver.rejections)
        if self.cfg.grammar == "growing" and c > 1:   # Stage 1b: the hidden grammar grows each cycle
            for gen in (self.train, self.valid, self.sealed, self.probe):
                gen.grow(self.cfg.world_grow)
        wake = self.cfg.samples * max(1, self.cfg.amp_margin)
        if self.cfg.oracle_window > 0 and self.channel is not None:
            self._oracle_sync(c)
        if self.channel is not None and self.arm != "frozen" and self.cfg.search_learn:
            self.channel.refit()
        # verified information: a solve the executor certified, worth -log2 of how likely a solve at that depth
        # was before this cycle (Laplace-smoothed). Solving what was already routine is worth ~0 bits.
        prior = {d: (sum(v[-20:]), len(v[-20:])) for d, v in self.rates.items()}
        bits, cost_at_depth = 0.0, []
        # novel information (meter v2): bits from solves beyond the best reach so far, kept only for depths whose
        # solve rate improved this cycle. A learner stuck at the same rate earns none: the old bits never ran out.
        best_reach_before, best_rate_before, frontier_bits = self._best_reach, dict(self._best_rate), {}
        failed = []
        wake_budget = self.cfg.search_budget * self.cfg.search_wake_mult if self.cfg.search_wake_mult > 1 else None
        for task, at in self._attempts(self.train.batch(self.frontier_depths()), wake,
                                       sequential=self.arm == "exemplars", learn=self.arm != "frozen",
                                       budget=wake_budget):
            tokens += at.cost
            self.rates.setdefault(task.depth, []).append(int(at.solved))
            if not at.solved:
                failed.append(task)
            if at.solved:
                s, n = prior.get(task.depth, (0, 0))
                bits += -math.log2((s + 1) / (n + 2))
                if task.depth > best_reach_before:
                    frontier_bits[task.depth] = frontier_bits.get(task.depth, 0.0) - math.log2((s + 1) / (n + 2))
                if at.cost > 0:     # LLM solves only: the symbolic channel costs symbol evaluations, not tokens
                    cost_at_depth.append((task.depth, math.log(at.cost)))
                solved += 1
                note = ("# steps: " + " | ".join(s.code() for s in task.steps) + "\n") if self.solver.reveal else ""
                self.corpus.append(note + at.code)
                self.corpus_meta.append({"cycle": c, "samples": at.samples, "depth": task.depth,
                                         "steps": tuple(str(s) for s in task.steps)})
                # source: who found it (the model writes code; the symbolic search finds a step program), so a
                # run with a student in the loop shows what the student itself contributed
                self.verified.append({"cycle": c, "depth": task.depth, "samples": at.samples,
                                      "examples": task.examples, "code": at.code, "program": list(at.program),
                                      "source": "symbolic" if at.program else "llm"})
        rates_now = self._rate()
        novel = sum(b for d, b in frontier_bits.items() if rates_now.get(d, 0.0) > best_rate_before.get(d, 0.0) + 1e-9)
        for d, r in rates_now.items():
            self._best_rate[d] = max(self._best_rate.get(d, 0.0), r)
        admitted, decisions, admission_tokens, admission_evals = 0, [], 0, 0
        self._failed = failed
        gate = self._structure_gate()
        validation = None
        if (self.arm in ("cac", "everything") and self.sym_admission is not None and self.channel.certified
                and gate.get("mine", True)):
            validation = self.valid.batch(self.frontier_depths()[: self.cfg.validation_per_cycle])
            # the search judges candidates on more tasks than the LLM can afford: they cost evaluations, not tokens
            extra = self.valid.batch(self.frontier_depths()[: max(0, self.cfg.symbolic_validation
                                                                  - len(validation))])
            n, sym_decisions, admission_evals = self._symbolic_sleep(c, validation + extra)
            admitted += n
            decisions += sym_decisions
        if self.arm in ("cac", "everything") and self.corpus and gate.get("mine", True):
            if validation is None:
                validation = self.valid.batch(self.frontier_depths()[: self.cfg.validation_per_cycle])
            if self.arm == "cac":
                baseline = self.admission.evaluate(self.library, validation)
                admission_tokens += baseline[1]
            proposals = self.miner.propose(self._mining_pool())
            admission_tokens += self.miner.last_tokens
            for name, src in proposals:
                if self.arm == "cac":
                    d = self.admission.decide(name, src, self.library, validation, c, baseline)
                    admission_tokens += d.evidence.get("cost", 0)
                else:
                    reason = "duplicate name" if name in self.library.entries else self.admission.safe(name, src)
                    d = type("D", (), {"name": name, "admitted": not reason, "reason": reason or "admitted",
                                       "evidence": {}})()
                decisions.append({"name": d.name, "admitted": d.admitted, "reason": d.reason, **d.evidence})
                if d.admitted:
                    self.library.add(Entry(name, src, c, d.evidence))
                    admitted += 1
                    if self.channel is not None:
                        self.channel.add_macro(name, self._chunk_of_helper(name, src))
        resolved = self._resolve(c, failed)
        retired = self._retire(c)
        samples = self.cfg.samples
        if self.arm in MATCHED:  # spend what cac spent on sleep as extra sealed samples
            ref = self.match_to["cycles"][c - 1] if c <= len(self.match_to["cycles"]) else None
            if ref and ref.get("sealed_tokens"):
                extra = ref.get("admission_tokens", 0) + ref["tokens"] - tokens
                factor = 1 + max(0.0, extra) / ref["sealed_tokens"]
                samples = max(1, round(self.cfg.samples * min(factor, self.cfg.max_match_factor)))
        sealed_budget = None   # matched/frozen: the symbol evaluations cac spent on admission, as sealed search
        if self.arm in MATCHED and self.channel is not None:
            ref = self.match_to["cycles"][c - 1] if c <= len(self.match_to["cycles"]) else None
            if ref and ref.get("admission_evals"):
                extra = ref["admission_evals"] / self.cfg.sealed_per_cycle
                sealed_budget = int(min(self.cfg.search_budget + extra,
                                        self.cfg.search_budget * self.cfg.max_match_factor))
        sealed_solved, sealed_tokens, reused = 0, 0, 0
        sealed = self.sealed.batch([self.cfg.sealed_depths[i % len(self.cfg.sealed_depths)]
                                    for i in range(self.cfg.sealed_per_cycle)])
        for _task, at in self._attempts(sealed, samples, learn=False, budget=sealed_budget):
            self.sealed_costs.append(at.cost)
            sealed_tokens += at.cost
            sealed_solved += at.solved
            reused += bool(at.solved and at.used)
        reach = self.reach()
        probe, probe_tokens = self._probe(reach)
        audit = self._audit(reach) if self.cfg.audit_every and (c % self.cfg.audit_every == 0
                                                               or c == self.cfg.cycles) else {}
        depths = {d for d, _ in cost_at_depth}
        slope = _ols([d for d, _ in cost_at_depth], [c for _, c in cost_at_depth]) if len(depths) >= 2 else None
        self._best_reach = max(self._best_reach, reach)
        # compute: tokens, plus symbol evaluations (search and admission) so a search-only run is not free
        compute = (tokens + admission_tokens + sealed_tokens + admission_evals
                   + (self.channel.evals if self.channel else 0) - getattr(self, "_evals_before", 0))
        self._evals_before = self.channel.evals if self.channel else 0
        self.meter.record(bits, compute, sealed_solved / self.cfg.sealed_per_cycle, slope, frontier=reach,
                          novel_bits=novel)
        rec = {"cycle": c, "train_solved": solved, "library": len(self.library), "admitted": admitted,
               "tokens": tokens, "admission_tokens": admission_tokens, "sealed_tokens": sealed_tokens,
               "admission_evals": admission_evals, "sealed_search_budget": sealed_budget, "resolved": resolved,
               "macros": len(self.channel.macros) if self.channel else 0,
               "sealed_samples": samples, "sealed_solve_rate": sealed_solved / self.cfg.sealed_per_cycle,
               "sealed_reuse": reused / sealed_solved if sealed_solved else 0.0,
               "decisions": decisions, "structure_gate": gate, "wake_samples": wake,
               "search_evals": self.channel.evals if self.channel else 0,
               "search_solved_total": self._search_hits,
               "search_steps": self.channel.step_evals if self.channel else 0,
               "retired": retired, "audit": audit,
               "verified_bits": round(bits, 3), "novel_bits": round(novel, 3), "depth_cost_slope": slope,
               "reach": reach,
               "probe": probe, "probe_tokens": probe_tokens,
               # why the LLM's completions failed this cycle (the 8 Dec run never recorded it)
               "llm_rejections": dict(sorted(((k, v - rejected_before.get(k, 0))
                                              for k, v in self.solver.rejections.items()
                                              if v > rejected_before.get(k, 0)), key=lambda kv: -kv[1])[:10]),
               "seconds": round(time.time() - t0, 1)}
        self.cycles.append(rec)
        return rec

    def _probe(self, reach: int) -> tuple[dict, int]:
        """Fresh sealed tasks at the reach and one and two deeper: does the reach hold on tasks never trained
        on, and how close is the next depth? Evaluation only; it never feeds the corpus or the library."""
        n = self.cfg.frontier_probe
        if n <= 0:
            return {}, 0
        depths = [max(1, reach + (i % 3)) for i in range(n)]
        out, cost = {}, 0
        for task, at in self._attempts(self.probe.batch(depths), self.cfg.samples, learn=False):
            cost += at.cost
            s = out.setdefault(str(task.depth), [0, 0])
            s[0], s[1] = s[0] + int(at.solved), s[1] + 1
        return out, cost

    # ------------------------------------------------------------------ the whole run
    def run(self, log=print) -> dict:
        for c in range(1, self.cfg.cycles + 1):
            r = self.cycle(c)
            log(f"[{self.arm} s{self.seed}] cycle {c:2d}  train {r['train_solved']:3d}/{self.cfg.train_per_cycle}  "
                f"sealed {r['sealed_solve_rate']:.2f}  reuse {r['sealed_reuse']:.2f}  library {r['library']:2d}  "
                f"+{r['admitted']}  tokens {r['tokens'] + r['admission_tokens'] + r['sealed_tokens']}  {r['seconds']}s")
            self._save()
        return self._save()

    def _save(self) -> dict:
        summary = {
            "arm": self.arm, "seed": self.seed, "config": asdict(self.cfg),
            "slope": cost_slope(self.sealed_costs),
            "elasticity": elasticity(self.cycles),
            "non_saturation": non_saturation([c["sealed_solve_rate"] for c in self.cycles]),
            "total_tokens": sum(c["tokens"] + c["admission_tokens"] + c["sealed_tokens"] for c in self.cycles),
            "reuse": (sum(c["sealed_reuse"] * c["sealed_solve_rate"] for c in self.cycles)
                      / max(sum(c["sealed_solve_rate"] for c in self.cycles), 1e-9)),
            "library": {e.name: {"code": e.code, "cycle": e.cycle, "uses": e.uses} for e in self.library.entries.values()},
            "ledger": self.library.ledger, "sealed_costs": self.sealed_costs, "cycles": self.cycles,
            "verified": self.verified,
            # sealed noise: a drop must exceed about two standard errors of a 3-cycle average to count (C3)
            "unboundedness": self.meter.report(tolerance=1 / math.sqrt(3 * self.cfg.sealed_per_cycle), window=3),
            "frontier": frontier_trend([c["reach"] for c in self.cycles], self.cfg.max_depth, seed=self.seed),
        }
        (self.out / f"{self.arm}__s{self.seed}.json").write_text(json.dumps(summary, indent=1, default=str))
        return summary


def frontier_trend(reach: list[int], ceiling: int, n_boot: int = 2000, seed: int = 0) -> dict:
    """Is the frontier still climbing late in the run? OLS slope of reach on cycle over the SECOND half, with a
    bootstrap CI over cycles; `still_rising` needs the lower bound above 0. `at_ceiling` flags a reach that
    hit the curriculum's own limit, where a plateau says nothing about the learner."""
    out = {"reach": reach, "final": reach[-1] if reach else 0, "max": max(reach, default=0),
           "at_ceiling": bool(reach) and max(reach) >= ceiling}
    half = reach[len(reach) // 2:]
    xs = list(range(len(reach) - len(half) + 1, len(reach) + 1))
    if len(half) < 4:
        return out | {"late_slope": None, "ci": None, "still_rising": False}
    rng, boots = random.Random(seed), []
    for _ in range(n_boot):
        idx = [rng.randrange(len(half)) for _ in half]
        if len({xs[i] for i in idx}) > 1:
            boots.append(_ols([xs[i] for i in idx], [half[i] for i in idx]))
    boots.sort()
    lo, hi = boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1]
    return out | {"late_slope": _ols(xs, half), "ci": (lo, hi), "still_rising": lo > 0}
