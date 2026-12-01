"""Verification: combining weak verifiers, and choosing thresholds with a finite-sample guarantee.

    ensemble.py   VerifierEnsemble: weak verifiers weighted by their measured accuracy (Weaver-style)
    gap.py        relative_gap: may this model verify itself in this domain? (Song et al.)
    ltt.py        learn_then_test: the laxest threshold whose error rate is certified <= alpha

Calibration labels must come from tier A/B oracles or a fixed audit set, never from the model itself.
"""

from .ensemble import VerifierEnsemble
from .gap import GapEstimate, relative_gap
from .ltt import binomial_cdf, learn_then_test

__all__ = ["VerifierEnsemble", "learn_then_test", "binomial_cdf", "relative_gap", "GapEstimate"]
