"""Basic layers: normalisation, rotary positions, and a linear layer that hosts fast weights."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ActiveSet:
    """Switchboard shared by every layer of one cortex: which fast weights are switched on now."""

    def __init__(self):
        self.adapters: list = []
        self.overlays: list = []


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return self.w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


class Rotary:
    """Rotary position embedding (cos/sin tables are kept as buffers on the cortex)."""

    @staticmethod
    def tables(max_len: int, head_dim: int, base: float):
        inv = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        f = torch.outer(torch.arange(max_len).float(), inv)
        return torch.cos(f), torch.sin(f)

    @staticmethod
    def apply(x, cos, sin):
        T = x.shape[-2]
        cos, sin = cos[:T], sin[:T]
        x1, x2 = x[..., ::2], x[..., 1::2]
        return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class AdaptiveLinear(nn.Module):
    """A linear layer that also applies the low-rank deltas of whichever LoRA adapters are active.

    `out_k` / `in_k` slice the weight for elastic (nested, MatFormer-style) widths.
    """

    def __init__(self, d_in: int, d_out: int, name: str, active: ActiveSet, std: float = 0.02):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(d_out, d_in) * std)
        self.name, self.active, self.d_in, self.d_out = name, active, d_in, d_out

    def forward(self, x, out_k: int | None = None, in_k: int | None = None):
        W = self.weight
        if out_k is not None:
            W = W[:out_k]
        if in_k is not None:
            W = W[:, :in_k]
        y = F.linear(x, W)
        for adapter in self.active.adapters:
            pair = adapter.factors(self.name)
            if pair is None:
                continue
            A, B = pair
            if in_k is not None:
                A = A[:, :in_k]
            if out_k is not None:
                B = B[:out_k]
            y = y + (x @ A.t()) @ B.t() * adapter.scale
        return y
