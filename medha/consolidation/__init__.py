"""Consolidation: moving knowledge from episodic memory into weights (what happens during sleep).

One write = a target (where) x an objective (what) x a replay policy (which old memories) x a drift anchor.

    item.py       Item (a memory: context + questions), QueryRow, in_context()
    context.py    WriteContext: what a write's parts share (student, frozen teacher, fast weights)
    targets/      where a write may change the model
    objectives/   what a write optimises
    replay/       which earlier memories to rehearse
    anchor.py     DriftAnchor: KL to the frozen model on background prompts
    writer.py     Writer: builds the four parts from a WriteConfig and runs one write
"""

from .anchor import DriftAnchor
from .context import WriteContext
from .item import CONTEXT_CLOSE, CONTEXT_OPEN, Item, QueryRow, in_context
from .objectives import DreamDistillation, Objective, SupervisedObjective
from .replay import NoReplay, RandomReplay, ReplayPolicy, WeakestFirstReplay
from .targets import (
    CertifiedSlotTarget,
    FullTarget,
    LoRATarget,
    OverlayTarget,
    ParameterTarget,
    SparseSlotTarget,
)
from .writer import Writer

__all__ = [
    "DriftAnchor", "WriteContext", "Item", "QueryRow", "in_context", "CONTEXT_OPEN", "CONTEXT_CLOSE",
    "Objective", "SupervisedObjective", "DreamDistillation", "ReplayPolicy", "NoReplay", "RandomReplay",
    "WeakestFirstReplay", "ParameterTarget", "FullTarget", "LoRATarget", "SparseSlotTarget", "CertifiedSlotTarget", "OverlayTarget",
    "Writer",
]
