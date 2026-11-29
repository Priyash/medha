"""Consolidation: moving knowledge from episodic memory into weights."""

from .anchor import DriftAnchor
from .context import WriteContext
from .item import CONTEXT_CLOSE, CONTEXT_OPEN, Item, QueryRow, in_context
from .objectives import DreamDistillation, Objective, SupervisedObjective
from .replay import NoReplay, RandomReplay, ReplayPolicy, WeakestFirstReplay
from .targets import FullTarget, IsolatedSlotTarget, LoRATarget, OverlayTarget, ParameterTarget, SparseSlotTarget
from .writer import Writer

__all__ = [
    "DriftAnchor", "WriteContext", "Item", "QueryRow", "in_context", "CONTEXT_OPEN", "CONTEXT_CLOSE",
    "Objective", "SupervisedObjective", "DreamDistillation", "ReplayPolicy", "NoReplay", "RandomReplay",
    "WeakestFirstReplay", "ParameterTarget", "FullTarget", "LoRATarget", "SparseSlotTarget", "IsolatedSlotTarget", "OverlayTarget",
    "Writer",
]
