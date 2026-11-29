"""Sparse key-value memory layer: the cortex's writable long-term store.

Each token reads only the top-k of N slots, so gradients reach only those rows. New knowledge
can therefore be written into a handful of slots that this knowledge uses far more than ordinary
data does (TF-IDF): the idea behind Sparse Memory Finetuning (Lin et al. 2025), built on Memory
Layers at Scale (Berges et al. 2024).

Keeping slots diverse matters: if a few slots serve every token, writing into them disturbs
everything. Three measures prevent that "slot collapse":
  - cosine scores with a learned temperature (no key can dominate by growing its norm),
  - noisy top-k while pretraining (unused slots keep getting tried),
  - a load-balancing loss while pretraining (as in mixture-of-experts routing).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import ActiveSet, AdaptiveLinear, RMSNorm


class SparseMemoryLayer(nn.Module):
    def __init__(self, d: int, n_slots: int, topk: int, name: str, active: ActiveSet, value_std: float = 0.02):
        super().__init__()
        self.norm = RMSNorm(d)
        self.q = AdaptiveLinear(d, d, f"{name}.q", active)
        self.keys = nn.Parameter(torch.randn(n_slots, d) / math.sqrt(d))
        # value_std=0 makes a retrofitted layer start as an exact no-op on a pretrained model
        self.values = nn.Parameter(torch.randn(n_slots, d) * value_std)
        self.log_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.n_slots, self.topk, self.active = n_slots, topk, active
        self.register_buffer("bg_counts", torch.zeros(n_slots))
        self.register_buffer("bg_total", torch.zeros(()))
        self.recording = False
        self.last_idx = None
        self.explore = 0.0          # noise added to scores while pretraining
        self.balance = False        # compute the load-balancing loss while pretraining
        self.aux_loss = None

    def scores(self, x):
        q = F.normalize(self.q(self.norm(x)), dim=-1)
        k = F.normalize(self.keys, dim=-1)
        return (q @ k.t()) * self.log_scale.exp()

    def forward(self, x):
        s = self.scores(x)
        s_pick = s + self.explore * torch.randn_like(s) if self.explore > 0 else s
        _, idx = s_pick.topk(self.topk, dim=-1)
        weights = torch.softmax(s.gather(-1, idx), dim=-1)
        v = F.embedding(idx, self.values)
        for overlay in self.active.overlays:  # private, per-owner changes to the slots
            v = v + F.embedding(idx, overlay.delta)
        if self.recording:
            self.last_idx = idx.detach()
        if self.balance:
            frac = torch.bincount(idx.flatten(), minlength=self.n_slots).float() / idx.numel()
            prob = torch.softmax(s, -1).flatten(0, -2).mean(0)
            self.aux_loss = self.n_slots * (frac * prob).sum()
        return (weights.unsqueeze(-1) * v).sum(-2)

    def usage(self) -> dict:
        c = self.bg_counts
        top = c.sort(descending=True).values
        total = c.sum().clamp(min=1)
        return {"slots_used": int((c > 0).sum()), "top16_share": float(top[:16].sum() / total)}

    @torch.no_grad()
    def add_background(self, idx, mask):
        used = idx[mask.bool()].flatten()
        self.bg_counts += torch.bincount(used, minlength=self.n_slots).float()
        self.bg_total += used.numel()

    @torch.no_grad()
    def select_slots(self, idx, mask, topt: int) -> torch.Tensor:
        """The `topt` slots most specific to this data: high use here, low use in background data."""
        used = idx[mask.bool()].flatten()
        tf = torch.bincount(used, minlength=self.n_slots).float()
        tf = tf / tf.sum().clamp(min=1)
        idf = torch.log((self.bg_total + 1) / (self.bg_counts + 1))
        score = tf * idf
        score[tf == 0] = -1.0
        k = max(1, min(topt, int((tf > 0).sum())))
        return score.topk(k).indices
