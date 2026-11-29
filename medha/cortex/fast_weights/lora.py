"""LoRA adapters: a rank-r change to every linear layer (Hu et al. 2021). B starts at zero, so a new
adapter changes nothing until it learns.
"""

from __future__ import annotations

import math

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
