"""The registry of discovery problems: one module per problem family, one class per problem."""

from __future__ import annotations

from ..problem import Problem
from .autocorrelation import Autocorrelation62
from .autocorrelation_family import AutocorrelationFamily62
from .bin_packing import BinPacking
from .erdos_overlap import ErdosMinimumOverlap65
from .erdos_overlap_family import ErdosOverlapFamily65, ErdosOverlapHybrid65
from .max_min_ratio import MaxMinRatio650
from .isosceles_grid import IsoscelesGrid659
from .korenblum import Korenblum68a
from .korenblum_family import KorenblumFamily68a
from .min_autocorrelation import MinAutocorrelation66
from .min_autocorrelation_family import MinAutocorrelationFamily66
from .no_five_sphere import NoFiveOnSphere660
from .no_five_sphere_policy import NoFiveSpherePolicy660
from .ring_loading import RingLoading661
from .second_autocorrelation import SecondAutocorrelation63
from .second_autocorrelation_family import SecondAutocorrelationFamily63
from .signed_autocorrelation import SignedAutocorrelation64
from .signed_autocorrelation_family import SignedAutocorrelationFamily64b, SignedAutocorrelationHybrid64b
from .signed_search import SignedSearch64b
from .signed_search_genome import SignedSearchGenome64b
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
# 6.5 hybrid (20 Dec 2026): base = our certified 0.3808728433 refinement of TTT-Discover's function
# (data/constructions/6.5_medha_n2400_from_ttt.json); "build on an existing solution"
PROBLEMS.update({p.key: p for p in (ErdosOverlapHybrid65(),)})
# more structured families (19 Dec 2026): does "the model proposes structure, the optimiser fits, the exact scorer
# certifies" generalise? 6.2 (upper bound), 6.3 and 6.6 (lower bounds: the engine minimises minus the score)
PROBLEMS.update({p.key: p for p in (AutocorrelationFamily62(), SecondAutocorrelationFamily63(),
                                    MinAutocorrelationFamily66())})
# a benchmark outside mathematics (19 Dec 2026): online bin packing heuristics (FunSearch's showcase), a priority function
# the model writes and a fixed engine fits (problems/bin_packing.py)
PROBLEMS.update({p.key: p for p in (BinPacking(),)})
# Tao's optimization-constants 68a (20 Dec 2026): Korenblum's constant, upper bound (exact certificates,
# problems/korenblum.py), and its structured-family version
PROBLEMS.update({p.key: p for p in (Korenblum68a(), KorenblumFamily68a())})

# search-program mode (21 Dec 2026, problems/signed_search.py): the model writes the search strategy that drives a fixed,
# budgeted optimiser; graded cases start at converged local optima, so only escaping to better basins scores
PROBLEMS.update({p.key: p for p in (SignedSearch64b(),)})
# strategy-genome mode (24 Dec 2026, problems/signed_search_genome.py; research/PREREG_64bg.md): the same engine and graded
# cases, every arm's child a genome of the 6.4bp random-strategy grammar, compiled by one compiler
PROBLEMS.update({p.key: p for p in (SignedSearchGenome64b(),)})


def get(key: str) -> Problem:
    try:
        return PROBLEMS[key]
    except KeyError:
        raise ValueError(f"unknown problem {key!r}; known: {sorted(PROBLEMS)}") from None


__all__ = ["PROBLEMS", "get"]
