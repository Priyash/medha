"""The no-LLM RANDOM-STRATEGY control for problem 6.4bp (problems/signed_search.py): every child is a search strategy
assembled AT RANDOM from a fixed grammar, in the same API (strategy(eng, rng)) and under the same limits as a model's
answer, run by the same engine with the same units budget and graded the same way. It answers "does the LLM matter, or
would any randomly configured search do?": an LLM arm has to beat this arm, the seed strategy (--control) and constant
jitter of the seed (--mutation-control).

    StrategyControlProposer(problem, mode="random", seed=0)      # run_discovery.py --family-control random

The grammar (each choice drawn per child; nothing is tuned per case):
    moves       1 or 2 of: an isotropic Gaussian kick; a kick on one random interval; smooth noise (a random
                piecewise-linear profile on K knots); a multiplicative perturbation; an interval reset to its mean; an
                interval reversed; (population >= 2) a splice of two members at a random cut; each with a random amplitude
                (log-uniform) relative to the RMS height and, for intervals, a random length share
    polish      the move's re-polish: beta_min in {30, 300, 3e3, 3e4}, stages in [3, 16], iters in {50, 100, 200, 400}
    acceptance  greedy; a threshold (accept when the value rises by less than T); or Metropolis at temperature T (T
                log-uniform in [1e-7, 1e-4])
    population  1, 2 or 4 members (the worst is replaced by an accepted child; the parent is the best or a random member)
    refresh     every R rounds (R in {none, 5, 10, 20}) a full polish of the best (beta_min 3e3, 9 stages, 400 iters)
    resolution  with probability 0.2, explore at n / 2 (each evaluation half the cost) until a share of the units is
                left, then resample the best to n and polish fully
Deterministic per seed (random.Random(seed)). No model is called; the answer's "model" is "strategy-control-random".
The grammar itself (sampler and compiler) lives in problems/signed_search_genome.py, shared with problem 6.4bg.
"""

from __future__ import annotations

import random

from ...gateway.client import Proposal
# the grammar (MOVES, g3, logu kept importable from here, where they were defined before 24 Dec 2026)
from .signed_search_genome import MOVES, compile_genome, g3, logu, sample_uniform  # noqa: F401

MODES = ("random",)


class StrategyControlProposer:
    def __init__(self, problem, mode: str = "random", seed: int = 0, name: str | None = None):
        if mode not in MODES:
            raise ValueError(f"6.4bp control mode must be one of {MODES}, not {mode!r}")
        self.problem, self.mode, self.seed = problem, mode, seed
        self.rng, self.calls = random.Random(seed), 0
        self.name = name or f"strategy-control-{mode}"

    def set_context(self, parents: list, archive: list) -> None:     # the loop's optional hook; this control ignores it
        pass

    def draw(self) -> tuple[str, str]:
        """One random strategy: (block, description). Since 24 Dec 2026 the grammar is the explicit genome of problem
        6.4bg (signed_search_genome.sample_uniform, compile_genome), drawn in this control's original order and compiled
        to its original text, so a seed gives the same strategies as before (tests/test_signed_search_genome.py)."""
        return compile_genome(sample_uniform(self.rng))

    def propose(self, prompts: list[str]) -> list[Proposal]:
        out = []
        for _ in prompts:
            self.calls += 1
            for _ in range(12):
                block, what = self.draw()
                if self.problem.check_program(self.problem.compose(block)) is None:
                    break
            out.append(Proposal(f"IDEA: {what}\n```python\n{block}```", self.name, 0, 0.0))
        return out


__all__ = ["StrategyControlProposer", "MODES"]
