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

from ..layers import ActiveSet, AdaptiveLinear, RMSNorm
from .side_slots import SideSlots


def _counts(idx: torch.Tensor, n: int) -> torch.Tensor:
    """bincount that works on every backend (CPU, CUDA, Apple MPS)."""
    return torch.zeros(n, device=idx.device).scatter_add_(0, idx.long(), torch.ones(idx.numel(), device=idx.device))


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
        self.side: SideSlots | None = None  # certified write-slots, created by the first certified write

    def enable_side(self, context: int = 1) -> SideSlots:
        if self.side is None:
            self.side = SideSlots(self.keys.shape[1], self.values.shape[1], context).to(self.keys.device)
        return self.side

    def queries(self, x):
        """Unit-length read queries. They depend only on layers below, never on the memory's contents."""
        return F.normalize(self.q(self.norm(x)), dim=-1)

    def scores(self, x):
        return (self.queries(x) @ F.normalize(self.keys, dim=-1).t()) * self.log_scale.exp()

    def forward(self, x):
        q = self.queries(x)
        s = (q @ F.normalize(self.keys, dim=-1).t()) * self.log_scale.exp()
        s_pick = s + self.explore * torch.randn_like(s) if self.explore > 0 else s
        _, idx = s_pick.topk(self.topk, dim=-1)
        weights = torch.softmax(s.gather(-1, idx), dim=-1)
        v = F.embedding(idx, self.values)
        for overlay in self.active.overlays:  # private, per-owner changes to the slots
            d = overlay.delta
            if d.shape[0] < self.n_slots:  # slots appended after this overlay was created
                d = F.pad(d, (0, 0, 0, self.n_slots - d.shape[0]))
            v = v + F.embedding(idx, d)
        if self.recording:
            self.last_idx, self.last_q = idx.detach(), q.detach()
        if self.balance:
            frac = _counts(idx.flatten(), self.n_slots) / idx.numel()
            prob = torch.softmax(s, -1).flatten(0, -2).mean(0)
            self.aux_loss = self.n_slots * (frac * prob).sum()
        out = (weights.unsqueeze(-1) * v).sum(-2)
        if self.side is not None:
            extra = self.side(q)
            if extra is not None:
                out = out + extra
        return out

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """Accept a state with a different number of slots (slots appended or rolled back)."""
        has_side = any(k.startswith(prefix + "side.") for k in state_dict)
        if self.side is None and has_side:
            self.enable_side()
        elif self.side is not None and not has_side and (prefix + "keys") in state_dict:
            self.side = None  # restoring a state from before the first certified write
        key = prefix + "keys"
        if key in state_dict and state_dict[key].shape[0] != self.n_slots:
            n, dev = state_dict[key].shape[0], self.keys.device
            self.keys = nn.Parameter(torch.empty(n, self.keys.shape[1], device=dev), requires_grad=self.keys.requires_grad)
            self.values = nn.Parameter(torch.empty(n, self.values.shape[1], device=dev),
                                       requires_grad=self.values.requires_grad)
            self.bg_counts = torch.zeros(n, device=dev)
            self.n_slots = n
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    @torch.no_grad()
    def kth_cosine(self, q: torch.Tensor) -> torch.Tensor:
        """For each unit query, the cosine of its k-th best slot: a new key below this is never read by it."""
        return (q @ F.normalize(self.keys, dim=-1).t()).topk(self.topk, dim=-1).values[..., -1]

    @torch.no_grad()
    def grow(self, new_keys: torch.Tensor) -> torch.Tensor:
        """Append slots with the given keys and zero values. Returns the new slot indices."""
        n = new_keys.shape[0]
        start = self.n_slots
        dev = self.keys.device
        self.keys = nn.Parameter(torch.cat([self.keys.data, new_keys.to(dev)]), requires_grad=self.keys.requires_grad)
        self.values = nn.Parameter(torch.cat([self.values.data, torch.zeros(n, self.values.shape[1], device=dev)]),
                                   requires_grad=self.values.requires_grad)
        self.bg_counts = torch.cat([self.bg_counts, torch.zeros(n, device=dev)])
        self.n_slots += n
        return torch.arange(start, start + n, device=dev)

    def usage(self) -> dict:
        c = self.bg_counts
        top = c.sort(descending=True).values
        total = c.sum().clamp(min=1)
        return {"slots_used": int((c > 0).sum()), "top16_share": float(top[:16].sum() / total)}

    @torch.no_grad()
    def add_background(self, idx, mask):
        used = idx[mask.bool()].flatten()
        self.bg_counts += _counts(used, self.n_slots)
        self.bg_total += used.numel()

    @torch.no_grad()
    def select_slots(self, idx, mask, topt: int) -> torch.Tensor:
        """The `topt` slots most specific to this data: high use here, low use in background data."""
        used = idx[mask.bool()].flatten()
        tf = _counts(used, self.n_slots)
        tf = tf / tf.sum().clamp(min=1)
        idf = torch.log((self.bg_total + 1) / (self.bg_counts + 1))
        score = tf * idf
        score[tf == 0] = -1.0
        k = max(1, min(topt, int((tf > 0).sum())))
        return score.topk(k).indices
