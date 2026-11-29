"""The writable long-term store inside the cortex.

    sparse_memory.py   SparseMemoryLayer: N key-value slots, each token reads its top-k
    side_slots.py      SideSlots: appended slots behind a whitened address and a certified hard gate (CPS)
"""

from .side_slots import SideSlots
from .sparse_memory import SparseMemoryLayer

__all__ = ["SparseMemoryLayer", "SideSlots"]
