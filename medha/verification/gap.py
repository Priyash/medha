"""The generation-verification gap (Song et al. 2024, "Mind the Gap"): can the model check its own work?

    gap = accuracy of answers the model's verifier keeps  -  accuracy of all answers
    relative gap = gap / (1 - accuracy of all answers)     (the share of the headroom the verifier recovers)

Small models (0.5B-7B) show non-positive gaps for most verification methods, and the gap varies by task.
So a model-internal verifier may enter CSE triage for a domain only if its relative gap there is
positive with a bootstrap lower bound > 0; otherwise the domain uses external verifiers (WACS tiers) only.
"""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass
class GapEstimate:
    base_accuracy: float
    kept_accuracy: float
    relative_gap: float
    lower: float
    trusted: bool


def relative_gap(correct, kept, n_boot: int = 2000, seed: int = 0) -> GapEstimate:
    """correct[i]: answer i is right (ground truth). kept[i]: the model's own verifier accepts it."""
    pairs = list(zip(correct, kept))

    def stat(ps):
        base = sum(c for c, _ in ps) / len(ps)
        k = [c for c, keep in ps if keep]
        if not k or base >= 1:
            return base, base, 0.0
        acc = sum(k) / len(k)
        return base, acc, (acc - base) / (1 - base)

    base, acc, rel = stat(pairs)
    rng = random.Random(seed)
    boots = sorted(stat([rng.choice(pairs) for _ in pairs])[2] for _ in range(n_boot))
    lower = boots[int(0.025 * n_boot)]
    return GapEstimate(base, acc, rel, lower, lower > 0)
