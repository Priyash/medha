"""One transformer block: attention, SwiGLU feed-forward, and optionally the sparse memory layer."""

from __future__ import annotations

import math

import torch.nn as nn
import torch.nn.functional as F

from ...config import CortexConfig
from ..layers import ActiveSet, AdaptiveLinear, RMSNorm, Rotary
from ..memory.sparse_memory import SparseMemoryLayer


class TransformerBlock(nn.Module):
    def __init__(self, cfg: CortexConfig, index: int, active: ActiveSet, has_memory: bool):
        super().__init__()
        d, hidden = cfg.d_model, int(cfg.ffn_mult * cfg.d_model)
        out_std = 0.02 / math.sqrt(2 * cfg.n_layer)
        self.n_head, self.hidden = cfg.n_head, hidden
        self.norm1, self.norm2 = RMSNorm(d), RMSNorm(d)
        self.q = AdaptiveLinear(d, d, f"b{index}.q", active)
        self.k = AdaptiveLinear(d, d, f"b{index}.k", active)
        self.v = AdaptiveLinear(d, d, f"b{index}.v", active)
        self.o = AdaptiveLinear(d, d, f"b{index}.o", active, std=out_std)
        self.w1 = AdaptiveLinear(d, hidden, f"b{index}.w1", active)
        self.w3 = AdaptiveLinear(d, hidden, f"b{index}.w3", active)
        self.w2 = AdaptiveLinear(hidden, d, f"b{index}.w2", active, std=out_std)
        self.mem = SparseMemoryLayer(d, cfg.mem_slots, cfg.mem_topk, f"b{index}.mem", active) if has_memory else None

    def attention(self, x, cos, sin):
        B, T, D = x.shape
        H = self.n_head
        q = Rotary.apply(self.q(x).view(B, T, H, D // H).transpose(1, 2), cos, sin)
        k = Rotary.apply(self.k(x).view(B, T, H, D // H).transpose(1, 2), cos, sin)
        v = self.v(x).view(B, T, H, D // H).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(out.transpose(1, 2).reshape(B, T, D))

    def feed_forward(self, x, width: float):
        k = None if width >= 1.0 else max(8, int(self.hidden * width))
        return self.w2(F.silu(self.w1(x, out_k=k)) * self.w3(x, out_k=k), in_k=k)

    def forward(self, x, cos, sin, width: float = 1.0):
        x = x + self.attention(self.norm1(x), cos, sin)
        x = x + self.feed_forward(self.norm2(x), width)
        if self.mem is not None:
            x = x + self.mem(x)
        return x
