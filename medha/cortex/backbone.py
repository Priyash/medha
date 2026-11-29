"""What every cortex must offer the rest of Medha, whether it is our own small transformer or a
billion-parameter pretrained model with a memory layer retrofitted into it.

The consolidation, inference, privacy and safety code only talks to this interface, so the same
sleep cycle runs unchanged on the 1M-parameter test bench and on a multi-billion-parameter base.
"""

from __future__ import annotations

import copy
from contextlib import contextmanager

import torch.nn as nn

from .layers import ActiveSet, AdaptiveLinear
from .memory.sparse_memory import SparseMemoryLayer


class Backbone(nn.Module):
    """Subclasses set `cfg` (with `max_len` and `d_model`), `tokenizer` and `active`, and implement `forward`."""

    tokenizer = None
    active: ActiveSet

    # ----------------------------------------------------------------- structure
    @property
    def memory(self) -> SparseMemoryLayer | None:
        for m in self.modules():
            if isinstance(m, SparseMemoryLayer):
                return m
        return None

    def linears(self) -> list[AdaptiveLinear]:
        """Layers that LoRA adapters can attach to."""
        return [m for m in self.modules() if isinstance(m, AdaptiveLinear)]

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @property
    def device(self):
        return next(self.parameters()).device

    # ----------------------------------------------------------------- memory routing
    @contextmanager
    def record_slots(self):
        """Record which memory slots fire during the block (for slot selection)."""
        mem = self.memory
        if mem is None:
            yield None
            return
        mem.recording = True
        try:
            yield mem
        finally:
            mem.recording = False

    # ----------------------------------------------------------------- copies and versions
    def frozen_copy(self) -> "Backbone":
        """A frozen copy to use as a teacher. Large backbones override this to share frozen weights."""
        return copy.deepcopy(self).eval()

    def mutable_state(self) -> dict:
        """Everything a self-update can change, for snapshots and rollback."""
        return self.state_dict()

    def load_mutable_state(self, state: dict) -> None:
        self.load_state_dict(state, strict=False)
