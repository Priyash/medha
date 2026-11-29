"""What a write optimises.

    base.py         Objective: the interface
    supervised.py   SupervisedObjective: cross-entropy on (question, answer) pairs
    dream.py        DreamDistillation: match the frozen original reading the memory in context
"""

from .base import Objective
from .dream import DreamDistillation
from .supervised import SupervisedObjective

__all__ = ["Objective", "SupervisedObjective", "DreamDistillation"]
