"""One CAC run: wake (solve at the frontier) -> sleep (mine, admit) -> sealed evaluation, for N cycles.

Arms (same backend, same task streams):
    cac           mine abstractions, admit only those that pass the admission test
    exemplars     no abstraction: retrieve the latest verified solutions as examples (Voyager-style memory)
    everything    mine abstractions and admit all that are safe (no extension or use test)
    matched       no library and no exemplars, but COMPUTE-MATCHED to cac: each cycle it may spend the tokens cac
                  spent on mining and admission as extra samples on the sealed tasks (Berlot-Attwell et al.
                  2024 found library gains vanish under compute matching; this arm tests exactly that)
Every cycle also records a reuse audit: the share of solved sealed tasks whose solution calls a library helper.
Streams use disjoint seeds: training (wake), validation (admission), sealed (evaluation only).
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .abstraction import AdmissionTest, Miner
from .backends import make_backend
from .dsl import TaskGenerator
from .library import Entry, Library
from .metrics import cost_slope, elasticity, non_saturation
from .sandbox import Executor
from .solver import Solver

ARMS = ("cac", "exemplars", "everything", "matched")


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
    band: tuple = (0.1, 0.6)            # frontier: depths solved this often are where learning happens
    max_match_factor: float = 8.0       # matched arm: at most this many times the normal sealed samples
    backend_kwargs: dict = field(default_factory=dict)
    grammar: str = "iid"                # "iid" = null stream; "latent" = structured; "growing" = Stage 1b
    alias_check: bool = False           # reject helpers that behave exactly like a primitive or an entry
    # CAC-R (reports/CAC at scale.md), each backed by a measured simulator failure:
    amp_margin: int = 1                 # C1 reach: wake solves with amp_margin x samples (charged in tokens)
    mine_k: int = 3                     # C4 absorption capacity: candidates proposed per cycle
    mine_window: int = 12               # C3 tracking: mine only the most recent verified solutions ...
    mine_hard_won: bool = False         # ... ranked hard-won first (more samples needed, newly reached depth)
    structure_gate: bool = False        # channel selection: mine only if verified solutions are compressible
    # The leads that survived their compute-matched controls (research/LEADS.md):
    search_channel: bool = False        # symbolic search with the self-distilled policy before the LLM
    search_depth: int = 4               # amplification margin: beyond the deployed solver's reach
    search_budget: int = 600            # symbol evaluations per task
    search_window: int = 30             # tracking: the policy is refit on the last N certified programs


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
        self.solver = Solver(self.backend, self.executor, cfg.samples, cfg.max_tokens, cfg.temperature, reveal)
        self.miner = Miner(self.backend, k=cfg.mine_k)
        fp = None
        if cfg.alias_check:
            from .equivalence import BehaviouralFingerprint
            fp = BehaviouralFingerprint(self.executor)
        self.admission = AdmissionTest(self.solver, self.executor, samples=cfg.admission_samples, fingerprint=fp)
        self.library = Library(cfg.library_max)
        # one hidden grammar per seed, shared by the train, validation and sealed streams
        self.train = TaskGenerator(1000 * seed + 1, grammar=cfg.grammar, grammar_seed=seed)
        self.valid = TaskGenerator(1000 * seed + 2, grammar=cfg.grammar, grammar_seed=seed)
        self.sealed = TaskGenerator(1000 * seed + 3, grammar=cfg.grammar, grammar_seed=seed)
        self.channel = None
        if cfg.search_channel:
            from .search_channel import SearchChannel
            self.channel = SearchChannel(cfg.search_depth, cfg.search_budget, cfg.search_window)
            if fp is None:
                from .equivalence import BehaviouralFingerprint
                fp = BehaviouralFingerprint(self.executor)
            self._fp = fp
        self.rates: dict[int, list[int]] = {}
        self.corpus: list[str] = []
        self.corpus_meta: list[dict] = []   # per verified solution: cycle, samples needed, depth, hidden steps
        self.sealed_costs: list[float] = []
        self.cycles: list[dict] = []
        self.match_to = match_to
        if arm == "matched" and match_to is None:
            raise ValueError("the matched arm needs the finished cac run of the same seed (run cac first)")

    # ------------------------------------------------------------------ curriculum
    def frontier_depths(self) -> list[int]:
        lo, hi = self.cfg.band
        rate = {d: sum(v[-20:]) / len(v[-20:]) for d, v in self.rates.items() if v}
        in_band = [d for d, r in rate.items() if lo <= r <= hi]
        nxt = min([d for d in range(1, 9) if rate.get(d, 0.0) < hi], default=8)
        pool = sorted(set(in_band + [nxt, max(1, nxt - 1)]))
        return [pool[i % len(pool)] for i in range(self.cfg.train_per_cycle)]

    def _exemplars(self) -> list[str]:
        return self.corpus[-3:] if self.arm == "exemplars" else []

    _search_hits = 0

    def _search(self, task):
        """The symbolic search channel: a verified hit costs symbol evaluations, not LLM tokens."""
        if self.channel is None:
            return None
        from .solver import Attempt
        prog = self.channel.solve(task)
        if prog is None:
            return None
        code = self.channel.code(prog)
        if not self.executor.verify(code, task.examples + task.tests).ok:
            return None   # fits the examples only: never certified without the full check
        self.channel.record(prog)
        self._search_hits += 1
        return Attempt(True, 0, 0, code, ())

    def _attempts(self, tasks, samples: int, sequential: bool = False):
        """Yield (task, attempt) in task order. The symbolic channel goes first (it depends only on the policy
        refitted at cycle start); the remaining tasks go to the LLM as one batch, because their prompts share
        the same library and exemplars. `sequential` keeps the one-by-one path for the wake phase of the
        exemplars arm, whose prompt shows the latest solutions and so changes after every solved task."""
        tasks = list(tasks)
        if sequential:
            for task in tasks:
                yield task, (self._search(task) or
                             self.solver.attempt(task, self.library, self._exemplars(), samples=samples))
            return
        found = [self._search(t) for t in tasks]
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
        t0, tokens = time.time(), 0
        solved = 0
        if self.cfg.grammar == "growing" and c > 1:   # Stage 1b: the hidden grammar grows each cycle
            for gen in (self.train, self.valid, self.sealed):
                gen.grow()
        wake = self.cfg.samples * max(1, self.cfg.amp_margin)
        if self.channel is not None:
            self.channel.refit()
        for task, at in self._attempts(self.train.batch(self.frontier_depths()), wake,
                                       sequential=self.arm == "exemplars"):
            tokens += at.cost
            self.rates.setdefault(task.depth, []).append(int(at.solved))
            if at.solved:
                solved += 1
                note = ("# steps: " + " | ".join(s.code() for s in task.steps) + "\n") if self.solver.reveal else ""
                self.corpus.append(note + at.code)
                self.corpus_meta.append({"cycle": c, "samples": at.samples, "depth": task.depth,
                                         "steps": tuple(str(s) for s in task.steps)})
        admitted, decisions, admission_tokens = 0, [], 0
        gate = self._structure_gate()
        if self.arm in ("cac", "everything") and self.corpus and gate.get("mine", True):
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
                        self.channel.add_macro(name, self._fp.chunk_of(name, src))
        samples = self.cfg.samples
        if self.arm == "matched":  # spend what cac spent on sleep as extra sealed samples
            ref = self.match_to["cycles"][c - 1] if c <= len(self.match_to["cycles"]) else None
            if ref and ref.get("sealed_tokens"):
                extra = ref.get("admission_tokens", 0) + ref["tokens"] - tokens
                factor = 1 + max(0.0, extra) / ref["sealed_tokens"]
                samples = max(1, round(self.cfg.samples * min(factor, self.cfg.max_match_factor)))
        sealed_solved, sealed_tokens, reused = 0, 0, 0
        sealed = self.sealed.batch([self.cfg.sealed_depths[i % len(self.cfg.sealed_depths)]
                                    for i in range(self.cfg.sealed_per_cycle)])
        for task, at in self._attempts(sealed, samples):
            self.sealed_costs.append(at.cost)
            sealed_tokens += at.cost
            sealed_solved += at.solved
            reused += bool(at.solved and at.used)
        rec = {"cycle": c, "train_solved": solved, "library": len(self.library), "admitted": admitted,
               "tokens": tokens, "admission_tokens": admission_tokens, "sealed_tokens": sealed_tokens,
               "sealed_samples": samples, "sealed_solve_rate": sealed_solved / self.cfg.sealed_per_cycle,
               "sealed_reuse": reused / sealed_solved if sealed_solved else 0.0,
               "decisions": decisions, "structure_gate": gate, "wake_samples": wake,
               "search_evals": self.channel.evals if self.channel else 0,
               "search_solved_total": self._search_hits,
               "seconds": round(time.time() - t0, 1)}
        self.cycles.append(rec)
        return rec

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
        }
        (self.out / f"{self.arm}__s{self.seed}.json").write_text(json.dumps(summary, indent=1, default=str))
        return summary
