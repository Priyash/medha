"""Certifying programs without a reference: dual execution agreement + Learn-then-Test (Sweep-3 Lead 4).

When the only check is a few input/output examples, several programs fit them and most are wrong
elsewhere (a false accept). CodeT-style consensus: collect the programs that fit, run them all on fresh
probe inputs, cluster them by behaviour, and certify the largest cluster only if it holds a large enough
share of the candidates. The share threshold is calibrated by Learn-then-Test on an externally labelled
calibration set, so that P(false accept) <= alpha with probability >= 1 - delta (the bound assumes the
calibration tasks resemble the stream; refresh it each generation).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from .ltt import learn_then_test


@dataclass
class Consensus:
    program: tuple | None
    share: float          # fraction of candidates in the winning behaviour cluster
    candidates: int


def consensus(candidates, run, probes) -> Consensus:
    """candidates: programs that fit the visible examples. run(program, x) -> output (or an error marker)."""
    if not candidates:
        return Consensus(None, 0.0, 0)
    clusters = defaultdict(list)
    for p in candidates:
        key = []
        for x in probes:
            try:
                key.append(repr(run(p, list(x))))
            except Exception as e:  # noqa: BLE001
                key.append(type(e).__name__)
        clusters[tuple(key)].append(p)
    best = max(clusters.values(), key=lambda ps: (len(ps), -min(len(p) for p in ps)))
    return Consensus(min(best, key=len), len(best) / len(candidates), len(candidates))


def calibrate_share(scores, correct, alpha: float = 0.05, delta: float = 0.1):
    """The lowest consensus-share threshold whose false-accept rate is certified <= alpha (or None)."""
    return learn_then_test(scores, correct, alpha=alpha, delta=delta,
                           grid=sorted({round(s, 3) for s in scores}))
