"""Amplification and compilation efficiency, measured (the CEI-LCG compile step's stop rules).

    a_g  solve rate of weights + library + search at budget C (sealed tasks)
    s_g  solve rate of weights alone at budget c << C (same sealed tasks)
    G_g  = a_g - s_g                                  the amplification gap
    eta_g = (s_{g+1} - s_g) / G_g                     compilation efficiency (paired bootstrap CI)

s_{g+1} = s_g + eta_g * G_g holds by definition, so eta is only informative as a pre-registered lower
bound. The literature (ReST-EM, R-Zero, PBE fine-tuning) predicts eta decays across generations, so the
CollapseGuard stops compiling (retire, grow or switch domain) instead of assuming it stays positive.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


def paired_bootstrap(xs, ys, n_boot: int = 2000, seed: int = 0):
    """Mean of (y - x) per task, with a 95% CI. xs, ys: per-task 0/1 (or scores) on the same tasks."""
    d = [y - x for x, y in zip(xs, ys)]
    rng = random.Random(seed)
    boots = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n_boot))
    return sum(d) / len(d), boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]


@dataclass
class EtaEstimate:
    gap: float
    eta: float
    lower: float
    upper: float


def estimate_eta(s_g, a_g, s_next, n_boot: int = 2000, seed: int = 0) -> EtaEstimate:
    """Per-task 0/1 outcomes on the same sealed tasks: base weights now, amplified now, base weights next."""
    gap = sum(a_g) / len(a_g) - sum(s_g) / len(s_g)
    if gap <= 0:
        return EtaEstimate(gap, float("nan"), float("nan"), float("nan"))
    m, lo, hi = paired_bootstrap(s_g, s_next, n_boot, seed)
    return EtaEstimate(gap, m / gap, lo / gap, hi / gap)


def entropy(programs) -> float:
    counts: dict = {}
    for p in programs:
        counts[p] = counts.get(p, 0) + 1
    n = sum(counts.values())
    return -sum(c / n * math.log2(c / n) for c in counts.values()) if n else 0.0


class CollapseGuard:
    """Stop compiling (and revert to the previous checkpoint) when any pre-registered rule fires."""

    def __init__(self, eta_min: float = 0.0, max_diversity_drop: float = 0.3, capability_floor: float = 0.20,
                 max_coverage_drop: float = 0.0):
        self.eta_min, self.max_drop, self.floor = eta_min, max_diversity_drop, capability_floor
        self.max_coverage_drop = max_coverage_drop

    def check(self, eta: EtaEstimate, diversity_before: float, diversity_after: float, pass_at_64: float,
              coverage_before: float | None = None, coverage_after: float | None = None) -> list[str]:
        """coverage_*: pass@k at a LARGE k before/after compiling (CAC-R condition C2, reach preservation):
        a student that gains pass@1 but loses coverage at large k has removed mass from unsolved tasks."""
        reasons = []
        if coverage_before is not None and coverage_after is not None and \
                coverage_before - coverage_after > self.max_coverage_drop:
            reasons.append(f"pass@k coverage fell {coverage_before:.3f} -> {coverage_after:.3f} (reach lost)")
        if not (eta.lower > self.eta_min):
            reasons.append(f"eta lower bound {eta.lower:.3f} <= {self.eta_min}")
        if diversity_before > 0 and (diversity_before - diversity_after) / diversity_before > self.max_drop:
            reasons.append(f"solution diversity fell {diversity_before:.2f} -> {diversity_after:.2f} bits")
        if pass_at_64 < self.floor:
            reasons.append(f"pass@64 {pass_at_64:.2f} below the capability gate {self.floor}")
        return reasons


def stable_rank(weight) -> float:
    """||W||_F^2 / ||W||_2^2: falls when a layer's effective capacity collapses (loss of plasticity)."""
    import torch

    w = weight.detach().float()
    s = torch.linalg.matrix_norm(w, ord=2)
    return float((w.norm() ** 2) / (s ** 2)) if s > 0 else 0.0


def dormant_fraction(activations, tau: float = 0.01) -> float:
    """Share of units whose mean |activation| is below tau x the layer average (Dohare et al.; Sokar et al.).
    activations: [samples, units]. Rising across compile cycles means plasticity is being lost."""
    a = activations.detach().float().abs().mean(0)
    return float((a < tau * a.mean()).float().mean()) if a.numel() else 0.0
