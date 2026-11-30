"""Autonomy: the unattended self-evolution cycle (research lead WACS, World-Anchored Certified Self-Play).

    ledger.py   Ledger: append-only, hash-chained record of every cycle (tamper-evident)
    heuristics.py  bounded heuristic self-tuning, adopted only by sealed, compute-matched A/B tests
    cycle.py    AutonomousLoop: choose a cell by learning progress -> grounded triage -> CSE
                transactions into CPS slots -> sealed audit -> keep, or roll back exactly and quarantine

What may run with no human present, and what is hard-blocked, is listed in docs/experiments/WACS.md.
"""

from .cycle import AutonomousLoop, CycleRecord
from .heuristics import HeuristicSpace, Knob, ProtectedFiles, Trial, adopt, holm
from .ledger import Ledger

__all__ = ["AutonomousLoop", "CycleRecord", "Ledger", "HeuristicSpace", "Knob", "ProtectedFiles", "Trial",
           "adopt", "holm"]
