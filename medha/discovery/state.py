"""The run's shared state: every program tried, the islands that hold them, the best construction, and the cost ledger.

Every node of the loop (loop.py) reads and updates one RunState. It is plain data and saves to one JSON file, so:
  - a killed session resumes from its last save;
  - a run is auditable afterwards (every program, its parent, its score, what it cost);
  - nothing depends on the orchestration framework (graph.py adds LangGraph on top of the same nodes).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Program:
    id: int
    code: str
    island: int
    parent: int | None            # None: a seed program
    generation: int
    fitness: float = -math.inf    # higher is better for every problem (Problem.fitness); -inf: invalid
    value: float = math.nan       # the problem's own score
    reason: str = ""              # why it failed, when it did
    stage: str = ""               # how far the evaluation cascade got: "check" | "smoke" | "full"
    model: str = ""               # which LLM (and settings) wrote it
    patch: str = "full"           # "full" rewrite | "diff" | "crossover" | "seed"
    tokens: int = 0               # prompt + completion tokens spent on it
    gen_seconds: float = 0.0      # LLM time
    eval_seconds: float = 0.0     # sandbox time
    children: int = 0             # offspring count (selection favours programs with few)
    detail: dict = field(default_factory=dict)

    @property
    def valid(self) -> bool:
        return math.isfinite(self.fitness)


@dataclass
class Ledger:
    llm_calls: int = 0
    tokens: int = 0
    gen_seconds: float = 0.0
    eval_seconds: float = 0.0
    evaluations: int = 0
    failures: dict = field(default_factory=dict)     # reason class -> count

    def fail(self, why: str) -> None:
        key = why.split(":")[0][:60] or "unknown"
        self.failures[key] = self.failures.get(key, 0) + 1


@dataclass
class RunState:
    problem: str
    seed: int
    islands: int
    programs: list[Program] = field(default_factory=list)
    best_construction: object = None
    best_value: float = math.nan
    best_program: int | None = None
    start_value: float = math.nan                      # the starting construction's score (baseline or start_from)
    generation: int = 0
    scratchpad: list[str] = field(default_factory=list)
    ledger: Ledger = field(default_factory=Ledger)
    history: list[dict] = field(default_factory=list)  # one row per generation: best value, valid share, cost so far
    seed_grade: float = math.nan                       # graded mode (grading.py): the first seed program's grade

    # ------------------------------------------------------------------ queries
    def by_id(self, pid: int) -> Program:
        return self.programs[pid]

    def island(self, i: int) -> list[Program]:
        return [p for p in self.programs if p.island == i]

    def valid_on(self, i: int) -> list[Program]:
        return [p for p in self.island(i) if p.valid]

    def ancestry(self, pid: int | None) -> list[dict]:
        """The chain from program pid back to its seed: each link's model, patch kind, value and fitness gain over its
        own parent (None for a seed, or when either is invalid), so credit for a result can be traced."""
        out = []
        while pid is not None:
            p = self.by_id(pid)
            par = None if p.parent is None else self.by_id(p.parent)
            gain = p.fitness - par.fitness if par is not None and p.valid and par.valid else None
            out.append({"id": p.id, "generation": p.generation, "model": p.model, "patch": p.patch, "value": p.value,
                        "fitness": p.fitness, "gain": gain, "parent": p.parent})
            pid = p.parent
        return out

    # ------------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        tmp = Path(str(path) + ".tmp")
        tmp.write_text(json.dumps(asdict(self), allow_nan=True))
        tmp.replace(path)                                  # atomic: a kill mid-write leaves the last good file

    @classmethod
    def load(cls, path: str | Path) -> "RunState":
        d = json.loads(Path(path).read_text())
        d["programs"] = [Program(**p) for p in d["programs"]]
        d["ledger"] = Ledger(**d["ledger"])
        return cls(**d)


__all__ = ["Program", "Ledger", "RunState"]
