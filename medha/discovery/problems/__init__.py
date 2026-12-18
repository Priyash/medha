"""The registry of discovery problems: one module per problem family, one class per problem."""

from __future__ import annotations

from ..problem import Problem
from .autocorrelation import Autocorrelation62
from .erdos_overlap import ErdosMinimumOverlap65
from .max_min_ratio import MaxMinRatio650
from .isosceles_grid import IsoscelesGrid659
from .min_autocorrelation import MinAutocorrelation66
from .no_five_sphere import NoFiveOnSphere660
from .no_five_sphere_policy import NoFiveSpherePolicy660
from .ring_loading import RingLoading661
from .second_autocorrelation import SecondAutocorrelation63
from .signed_autocorrelation import SignedAutocorrelation64
from .sum_difference import SumDifference642

PROBLEMS: dict[str, Problem] = {p.key: p for p in (Autocorrelation62(), MinAutocorrelation66(), IsoscelesGrid659(100),
                                                   SumDifference642(), NoFiveOnSphere660(12), RingLoading661(),
                                                   NoFiveSpherePolicy660(12), NoFiveSpherePolicy660(11),
                                                   SecondAutocorrelation63(), SignedAutocorrelation64("a"),
                                                   SignedAutocorrelation64("b"))}
# more classical baselines (18 Dec 2026): Erdős minimum overlap (6.5) and max/min distance ratios (6.50)
PROBLEMS.update({p.key: p for p in (ErdosMinimumOverlap65(), MaxMinRatio650(2, 16), MaxMinRatio650(3, 14))})


def get(key: str) -> Problem:
    try:
        return PROBLEMS[key]
    except KeyError:
        raise ValueError(f"unknown problem {key!r}; known: {sorted(PROBLEMS)}") from None


__all__ = ["PROBLEMS", "get"]
