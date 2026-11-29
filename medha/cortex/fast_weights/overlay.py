"""Private slot overlays: one owner's change to the memory slots, used only when serving that owner and
deleted in one step. The shared cortex never trains on an owner's private data, so deleting their
overlay and episodes deletes what Medha learned from them exactly.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SlotOverlay(nn.Module):
    def __init__(self, model):
        super().__init__()
        mem = model.memory
        if mem is None:
            raise ValueError("slot overlays need a cortex with a memory layer")
        self.delta = nn.Parameter(torch.zeros(mem.n_slots, model.cfg.d_model, device=mem.values.device))

    def rows_used(self) -> int:
        return int((self.delta.detach().abs().sum(1) > 0).sum())
