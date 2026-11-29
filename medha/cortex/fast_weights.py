"""Fast weights: changes that sit on top of the shared cortex and can be switched on or off.

LoRAAdapter : a rank-r change to every linear layer (Hu et al. 2021). B starts at zero, so a new
              adapter changes nothing until it learns.
SlotOverlay : a private change to the memory slots, used only when serving its owner and deleted
              in one step. Because the shared cortex is never trained on an owner's private data,
              deleting their overlay and episodes deletes what Medha learned from them exactly.
"""

from __future__ import annotations

import math
from contextlib import contextmanager

import torch
import torch.nn as nn


class LoRAAdapter(nn.Module):
    def __init__(self, model, rank: int = 8, alpha: float | None = None):
        super().__init__()
        self.rank = rank
        self.scale = (alpha or rank) / rank
        self.A = nn.ParameterDict()
        self.B = nn.ParameterDict()
        device = next(model.parameters()).device
        for lin in model.linears():
            key = lin.name.replace(".", "_")
            self.A[key] = nn.Parameter(torch.randn(rank, lin.d_in, device=device) / math.sqrt(lin.d_in))
            self.B[key] = nn.Parameter(torch.zeros(lin.d_out, rank, device=device))

    def factors(self, name: str):
        key = name.replace(".", "_")
        return (self.A[key], self.B[key]) if key in self.A else None

    @torch.no_grad()
    def reset(self):
        for key in self.A:
            self.A[key].normal_(0, 1 / math.sqrt(self.A[key].shape[1]))
            self.B[key].zero_()

    @torch.no_grad()
    def merge_into(self, model, reset: bool = True):
        for lin in model.linears():
            pair = self.factors(lin.name)
            if pair is not None:
                lin.weight += (pair[1] @ pair[0]) * self.scale
        if reset:
            self.reset()

    @torch.no_grad()
    def absorb(self, other: "LoRAAdapter"):
        """Add another adapter's change exactly, then compress back to this rank (truncated SVD)."""
        for key in self.A:
            delta = self.B[key] @ self.A[key] * self.scale + other.B[key] @ other.A[key] * other.scale
            U, S, Vh = torch.linalg.svd(delta, full_matrices=False)
            root = S[: self.rank].sqrt() / math.sqrt(self.scale)
            self.B[key].copy_(U[:, : self.rank] * root)
            self.A[key].copy_(root[:, None] * Vh[: self.rank])

    def size(self) -> int:
        return sum(p.numel() for p in self.parameters())


class SlotOverlay(nn.Module):
    def __init__(self, model):
        super().__init__()
        mem = model.memory
        if mem is None:
            raise ValueError("slot overlays need a cortex with a memory layer")
        self.delta = nn.Parameter(torch.zeros(mem.n_slots, model.cfg.d_model, device=mem.values.device))

    def rows_used(self) -> int:
        return int((self.delta.detach().abs().sum(1) > 0).sum())


@contextmanager
def activate(model, *items):
    """Switch on the given LoRA adapters and slot overlays for the duration of the block."""
    items = [i for i in items if i is not None]
    prev = (model.active.adapters, model.active.overlays)
    model.active.adapters = [i for i in items if isinstance(i, LoRAAdapter)]
    model.active.overlays = [i for i in items if isinstance(i, SlotOverlay)]
    try:
        yield
    finally:
        model.active.adapters, model.active.overlays = prev
