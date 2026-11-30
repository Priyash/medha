"""Domain admission: how the set of things Medha can teach itself grows (CAC-G/CAC-R domain gate).

A new domain (cell) joins the self-play portfolio only if
  1. its VERIFIER is certified: on an anchored, externally labelled set, the false-positive rate of
     the verifier (accepting a wrong answer) is <= eps with confidence 1 - delta (exact binomial bound),
  2. its verified solutions have STRUCTURE (optional for the intrinsic channel): compressible beyond a
     shuffled null (compounding/structure.py), which decides whether the library channel is switched on.
Verifiers may be built by the model itself (tests, simulators, grounded checks): building verifiers is a
code-and-test task, so the loop can improve at it. But a verifier is never certified by the model: only by
labels from outside (Loeb: no system certifies its own successor).
"""

from __future__ import annotations

from dataclasses import dataclass

from ..verification.ltt import binomial_cdf


@dataclass
class DomainDecision:
    admit: bool
    fp_rate: float
    fp_upper_ok: bool
    channels: tuple
    reason: str


class DomainGate:
    def __init__(self, eps: float = 0.02, delta: float = 0.05, min_negatives: int = 100):
        self.eps, self.delta, self.min_negatives = eps, delta, min_negatives

    def certify(self, verifier, labelled) -> tuple[float, bool]:
        """labelled: [(candidate, is_correct)] from OUTSIDE the system. Returns (FP rate, certified)."""
        negatives = [c for c, ok in labelled if not ok]
        if len(negatives) < self.min_negatives:
            return float("nan"), False
        fp = sum(bool(verifier(c)) for c in negatives)
        # H0: true FP rate > eps. Reject (certify) if P(X <= fp | n, eps) <= delta.
        return fp / len(negatives), binomial_cdf(fp, len(negatives), self.eps) <= self.delta

    def decide(self, name: str, verifier, labelled, structure=None) -> DomainDecision:
        """structure: a ProbeResult from StreamCompressibilityProbe, or None if not yet measured."""
        fp, ok = self.certify(verifier, labelled)
        if not ok:
            return DomainDecision(False, fp, False, (), f"verifier for {name!r} not certified at eps={self.eps}")
        channels = ("intrinsic",) + (("library",) if structure is not None and structure.mine else ())
        return DomainDecision(True, fp, True, channels, "certified")
