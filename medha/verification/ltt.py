"""Learn-then-Test (Angelopoulos et al.): pick the acceptance threshold with a risk guarantee.

Thresholds are tested from strictest to laxest (fixed-sequence testing, no multiplicity correction
needed). At each one, H0 "error rate among accepted items > alpha" is rejected when the exact binomial
p-value is <= delta; the scan stops at the first threshold that fails. With probability >= 1 - delta,
the returned threshold's error rate on new items from the same distribution is <= alpha. The guarantee
is only as good as the calibration labels.
"""

from __future__ import annotations

import math


def binomial_cdf(k: int, n: int, p: float) -> float:
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def learn_then_test(scores, labels, alpha: float = 0.05, delta: float = 0.1, grid=None):
    """scores: verifier scores; labels: True if the item is really correct. Returns a threshold or None."""
    pairs = list(zip(scores, labels))
    grid = sorted(set(grid if grid is not None else scores), reverse=True)
    chosen = None
    for lam in grid:
        accepted = [y for s, y in pairs if s >= lam]
        if not accepted:
            continue
        errors = sum(not y for y in accepted)
        if binomial_cdf(errors, len(accepted), alpha) > delta:
            break
        chosen = lam
    return chosen
