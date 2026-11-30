"""Self-evolution: Medha decides what to learn from its own experience, writes it, tests it, and keeps
or exactly undoes each change.

    policy.py    ConsolidationPolicy: self-derived answers -> known / contested / untrusted / gap
                 GroundedPolicy: the same triage, decided by a ground-truth oracle (WACS)
    evolver.py   SelfEvolver: budgeted, verified, transactional sleep on certified side slots
"""

from .evolver import SelfEvolver, SleepLog
from .policy import Candidate, ConsolidationPolicy, GroundedPolicy

__all__ = ["SelfEvolver", "SleepLog", "ConsolidationPolicy", "Candidate", "GroundedPolicy"]
