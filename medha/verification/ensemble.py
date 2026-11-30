"""Weak verifiers, weighted by how often each is right on calibrated data (naive-Bayes log-odds)."""

from __future__ import annotations

import math


class VerifierEnsemble:
    def __init__(self, verifiers: dict):
        """verifiers: name -> fn(claim, evidence) -> score in [0, 1] (above 0.5 means 'supported')."""
        self.verifiers = dict(verifiers)
        self.weights = {n: 1.0 for n in self.verifiers}

    def fit(self, examples) -> dict:
        """examples: [(claim, evidence, label: bool)], labelled by a tier-A/B oracle or the audit set."""
        for name, fn in self.verifiers.items():
            right = sum((fn(c, e) > 0.5) == y for c, e, y in examples)
            acc = (right + 1) / (len(examples) + 2)          # Laplace-smoothed
            self.weights[name] = math.log(acc / (1 - acc))     # a verifier at chance gets weight 0
        return dict(self.weights)

    def score(self, claim, evidence) -> float:
        z = sum(w * (2 * fn(claim, evidence) - 1) for (n, fn), w in
                zip(self.verifiers.items(), self.weights.values()))
        return 1 / (1 + math.exp(-z))
