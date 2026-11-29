"""One CAC run: wake (solve at the frontier) -> sleep (mine, admit) -> sealed evaluation, for N cycles.

Arms (same backend, same budgets, same task streams):
    cac           mine abstractions, admit only those that pass the admission test
    exemplars     no abstraction: retrieve the latest verified solutions as examples (Voyager-style memory)
    everything    mine abstractions and admit all that are safe (no extension or use test)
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

ARMS = ("cac", "exemplars", "everything")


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
    backend_kwargs: dict = field(default_factory=dict)


class CACRun:
    def __init__(self, cfg: Config, arm: str, seed: int, out_dir: str | Path, backend=None):
        assert arm in ARMS, arm
        self.cfg, self.arm, self.seed = cfg, arm, seed
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.backend = backend or make_backend(cfg.backend, cfg.model, **cfg.backend_kwargs)
        self.executor = Executor()
        reveal = cfg.backend == "scripted"
        self.solver = Solver(self.backend, self.executor, cfg.samples, cfg.max_tokens, cfg.temperature, reveal)
        self.miner = Miner(self.backend)
        self.admission = AdmissionTest(self.solver, self.executor, samples=cfg.admission_samples)
        self.library = Library(cfg.library_max)
        self.train = TaskGenerator(1000 * seed + 1)
        self.valid = TaskGenerator(1000 * seed + 2)
        self.sealed = TaskGenerator(1000 * seed + 3)
        self.rates: dict[int, list[int]] = {}
        self.corpus: list[str] = []
        self.sealed_costs: list[float] = []
        self.cycles: list[dict] = []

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

    # ------------------------------------------------------------------ one cycle
    def cycle(self, c: int) -> dict:
        t0, tokens = time.time(), 0
        solved = 0
        for task in self.train.batch(self.frontier_depths()):
            at = self.solver.attempt(task, self.library, self._exemplars())
            tokens += at.cost
            self.rates.setdefault(task.depth, []).append(int(at.solved))
            if at.solved:
                solved += 1
                note = ("# steps: " + " | ".join(s.code() for s in task.steps) + "\n") if self.solver.reveal else ""
                self.corpus.append(note + at.code)
        admitted, decisions = 0, []
        if self.arm in ("cac", "everything") and self.corpus:
            validation = self.valid.batch(self.frontier_depths()[: self.cfg.validation_per_cycle])
            baseline = self.admission.evaluate(self.library, validation) if self.arm == "cac" else None
            for name, src in self.miner.propose(self.corpus):
                if self.arm == "cac":
                    d = self.admission.decide(name, src, self.library, validation, c, baseline)
                else:
                    reason = "duplicate name" if name in self.library.entries else self.admission.safe(name, src)
                    d = type("D", (), {"name": name, "admitted": not reason, "reason": reason or "admitted",
                                       "evidence": {}})()
                decisions.append({"name": d.name, "admitted": d.admitted, "reason": d.reason, **d.evidence})
                if d.admitted:
                    self.library.add(Entry(name, src, c, d.evidence))
                    admitted += 1
        sealed_solved = 0
        for task in self.sealed.batch([self.cfg.sealed_depths[i % len(self.cfg.sealed_depths)]
                                       for i in range(self.cfg.sealed_per_cycle)]):
            at = self.solver.attempt(task, self.library, self._exemplars())
            self.sealed_costs.append(at.cost)
            sealed_solved += at.solved
        rec = {"cycle": c, "train_solved": solved, "library": len(self.library), "admitted": admitted,
               "tokens": tokens, "sealed_solve_rate": sealed_solved / self.cfg.sealed_per_cycle,
               "decisions": decisions, "seconds": round(time.time() - t0, 1)}
        self.cycles.append(rec)
        return rec

    # ------------------------------------------------------------------ the whole run
    def run(self, log=print) -> dict:
        for c in range(1, self.cfg.cycles + 1):
            r = self.cycle(c)
            log(f"[{self.arm} s{self.seed}] cycle {c:2d}  train {r['train_solved']:3d}/{self.cfg.train_per_cycle}  "
                f"sealed {r['sealed_solve_rate']:.2f}  library {r['library']:2d}  +{r['admitted']}  {r['seconds']}s")
            self._save()
        return self._save()

    def _save(self) -> dict:
        summary = {
            "arm": self.arm, "seed": self.seed, "config": asdict(self.cfg),
            "slope": cost_slope(self.sealed_costs),
            "elasticity": elasticity(self.cycles),
            "non_saturation": non_saturation([c["sealed_solve_rate"] for c in self.cycles]),
            "library": {e.name: {"code": e.code, "cycle": e.cycle, "uses": e.uses} for e in self.library.entries.values()},
            "ledger": self.library.ledger, "sealed_costs": self.sealed_costs, "cycles": self.cycles,
        }
        (self.out / f"{self.arm}__s{self.seed}.json").write_text(json.dumps(summary, indent=1, default=str))
        return summary
