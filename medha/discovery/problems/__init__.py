"""The registry of discovery problems: one module per problem family, one class per problem."""

from __future__ import annotations

from ..problem import Problem
from .autocorrelation import Autocorrelation62
from .erdos_overlap import ErdosMinimumOverlap65
from .erdos_overlap_family import ErdosOverlapFamily65
from .max_min_ratio import MaxMinRatio650
from .isosceles_grid import IsoscelesGrid659
from .min_autocorrelation import MinAutocorrelation66
from .no_five_sphere import NoFiveOnSphere660
from .no_five_sphere_policy import NoFiveSpherePolicy660
from .ring_loading import RingLoading661
from .second_autocorrelation import SecondAutocorrelation63
from .signed_autocorrelation import SignedAutocorrelation64
from .signed_autocorrelation_family import SignedAutocorrelationFamily64b, SignedAutocorrelationHybrid64b
from .sum_difference import SumDifference642

PROBLEMS: dict[str, Problem] = {p.key: p for p in (Autocorrelation62(), MinAutocorrelation66(), IsoscelesGrid659(100),
                                                   SumDifference642(), NoFiveOnSphere660(12), RingLoading661(),
                                                   NoFiveSpherePolicy660(12), NoFiveSpherePolicy660(11),
                                                   SecondAutocorrelation63(), SignedAutocorrelation64("a"),
                                                   SignedAutocorrelation64("b"))}
# more classical baselines (18 Dec 2026): Erdős minimum overlap (6.5) and max/min distance ratios (6.50)
PROBLEMS.update({p.key: p for p in (ErdosMinimumOverlap65(), MaxMinRatio650(2, 16), MaxMinRatio650(3, 14))})
# structured-family mode (19 Dec 2026, medha/discovery/structured.py): the model writes a parametrised family, a fixed
# optimiser fits it
PROBLEMS.update({p.key: p for p in (SignedAutocorrelationFamily64b(), ErdosOverlapFamily65())})
# hybrid mode (19 Dec 2026): a fixed base construction (data/constructions/6.4b_medha_llm_hybrid_n1200.json) plus a
# model-designed correction
PROBLEMS.update({p.key: p for p in (SignedAutocorrelationHybrid64b(),)})


def get(key: str) -> Problem:
    try:
        return PROBLEMS[key]
    except KeyError:
        raise ValueError(f"unknown problem {key!r}; known: {sorted(PROBLEMS)}") from None


__all__ = ["PROBLEMS", "get"]
