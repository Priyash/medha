"""Curriculum: what to practise next, chosen by learning progress, only where an oracle can grade it.

    lp_bandit.py     LearningProgressBandit over cells (domain x language x skill)
    challenger.py    Challenger: regret-curated, novelty-gated self-proposed tasks (curiosity), ANNECS
    domain_gate.py   DomainGate: a domain joins only with an externally certified verifier; the structure
                     probe decides whether its library channel is on (CAC-R channel selection)
"""

from .challenger import Challenger, Proposal
from .domain_gate import DomainDecision, DomainGate
from .lp_bandit import Cell, LearningProgressBandit

__all__ = ["Cell", "LearningProgressBandit", "DomainGate", "DomainDecision", "Challenger", "Proposal"]
