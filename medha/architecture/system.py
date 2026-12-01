"""MedhaSystem: one object that wires the five layers and governance, with the dependency rule enforced.

Construction is explicit (each layer receives only what is below it), so the same system runs on a tiny
model in CI and on Qwen3-4B / Gemma 4 at scale. Every step is ledgered by governance; L5 is off unless
asked for, because it changes weights.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class MedhaSystem:
    # L1 Foundation
    model: object
    original: object = None                    # frozen copy used as teacher / KL reference
    # L2 Memory
    writer: object = None                      # consolidation.Writer with a certified target (CPS)
    # L3 Self-evolution
    oracle: object = None                      # grounding oracle (WACS)
    loop: object = None                        # autonomy.AutonomousLoop, built by `build_evolution`
    # L4 Compounding
    cac_config: object = None                  # compounding.Config (e.g. with search_channel=True)
    # L5 Growth
    growth_enabled: bool = False
    # G Governance
    sentinel: object = None
    ledger: object = None
    log: list = field(default_factory=list)

    def __post_init__(self):
        from ..autonomy import Ledger
        self.original = self.original or self.model
        self.ledger = self.ledger or Ledger()

    # ---------------------------------------------------------------- L2
    def build_memory(self, background, objective: str = "supervised", steps: int = 30):
        from ..config import WriteConfig
        from ..consolidation import Writer
        self.writer = Writer.build(WriteConfig(objective=objective, target="certified", steps=steps, cps_siblings=0),
                                   self.model, background=background)
        return self.writer

    # ---------------------------------------------------------------- L3 (needs L2 and G)
    def build_evolution(self, feed, cells=(("facts", "C"),), budget: int = 8, reader=None, k: int = 2):
        from ..autonomy import AutonomousLoop
        from ..curriculum import LearningProgressBandit
        from ..evolution import GroundedPolicy, SelfEvolver
        from ..grounding import CorpusOracle
        if self.writer is None or self.sentinel is None:
            raise RuntimeError("L3 needs L2 (build_memory) and governance (a sentinel) first")
        self.oracle = self.oracle or CorpusOracle(k=k)
        policy = GroundedPolicy(self.original, self.model, self.oracle, reader=reader)
        evolver = SelfEvolver(self.model, self.writer, self.original, budget=budget, policy=policy)
        bandit = LearningProgressBandit(epsilon=0.0)
        for name, tier in cells:
            bandit.add(name, tier)
        self.loop = AutonomousLoop(evolver, self.sentinel, bandit, feed, ledger=self.ledger)
        return self.loop

    # ---------------------------------------------------------------- L4
    def compounding(self, arm: str = "cac", seed: int = 0, out=None, backend=None):
        from ..compounding import CACRun
        if self.cac_config is None:
            raise RuntimeError("set cac_config (compounding.Config) first")
        run = CACRun(self.cac_config, arm, seed, out or "results/cac/system", backend=backend)
        return run

    # ---------------------------------------------------------------- L5
    def growth(self, encode, **kw):
        from ..compounding.compile import ReachPreservingDistiller
        if not self.growth_enabled:
            raise RuntimeError("L5 changes weights: enable it explicitly (growth_enabled=True)")
        return ReachPreservingDistiller(self.original, encode, **kw)

    # ---------------------------------------------------------------- G
    def step(self) -> dict:
        """One governed self-evolution cycle (L3 -> L2), ledgered."""
        if self.loop is None:
            raise RuntimeError("build_evolution first")
        rec = self.loop.step()
        self.log.append(rec)
        return {"cycle": rec.cycle, "accepted": rec.accepted, "committed": rec.committed,
                "rolled_back": rec.rolled_back, "halted": rec.halted}
