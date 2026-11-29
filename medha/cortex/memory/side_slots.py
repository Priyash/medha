"""Certified side slots: appended write-slots behind a whitened address and a hard gate.

Research lead "CPS" (research/LEADS.md). The native memory layer's read queries encode template and
position far more than subject, so new knowledge cannot be separated from old knowledge in that
space. After centring and whitening (fitted once on preserved queries, then frozen), the subject
dominates. A side slot opens only for addresses closer to its key than its radius, and the radius is
set just above the closest *preserved* address. Read queries depend only on frozen layers below the
memory, so every preserved sequence keeps bit-identical outputs, however many slots are added.

Slots come in three stages:
  0  independent : opens on its own certified radius
  1  subject gate: the answer-start key of one memory, with a certified radius
  2  conditional : opens only if its memory's subject gate opened earlier in the same sequence (a causal
                   running OR). No preserved sequence opens a subject gate, so these can use a wide
                   radius: better recall under new phrasings, and far fewer accidental openings.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SideSlots(nn.Module):
    """context: the address at position t joins the whitened queries of positions t-context+1 .. t, so a
    gate can require "this answer position, right after that subject" (more separable than one position)."""

    def __init__(self, d_q: int, d_v: int, context: int = 1):
        super().__init__()
        self.context = context
        self.register_buffer("mu", torch.zeros(d_q))
        self.register_buffer("W", torch.eye(d_q))
        self.register_buffer("fitted", torch.zeros((), dtype=torch.bool))
        self.register_buffer("keys", torch.zeros(0, d_q * context))
        self.register_buffer("theta", torch.zeros(0))
        self.register_buffer("owner", torch.zeros(0, dtype=torch.long))
        self.register_buffer("stage", torch.zeros(0, dtype=torch.long))
        self.values = nn.Parameter(torch.zeros(0, d_v))

    def __len__(self) -> int:
        return self.keys.shape[0]

    # ----------------------------------------------------------------- address space
    @torch.no_grad()
    def fit_address(self, q: torch.Tensor, eps: float = 1e-3) -> None:
        """Centre and ZCA-whiten on preserved queries. Done once: refitting would void every certificate."""
        if bool(self.fitted):
            return
        self.mu = q.mean(0)
        cov = torch.cov((q - self.mu).t()) + eps * torch.eye(q.shape[1], device=q.device)
        ev, U = torch.linalg.eigh(cov)
        self.W = U @ torch.diag(ev.clamp(min=eps).rsqrt()) @ U.t()
        self.fitted.fill_(True)

    def address(self, q: torch.Tensor) -> torch.Tensor:
        """q: (..., T, d) unit read queries of whole sequences -> (..., T, d * context) unit addresses."""
        w = F.normalize((q - self.mu) @ self.W, dim=-1)
        parts = [w] + [F.pad(w[..., :-k, :], (0, 0, k, 0)) for k in range(1, self.context)]
        return F.normalize(torch.cat(parts, dim=-1), dim=-1) if self.context > 1 else w

    # ----------------------------------------------------------------- reading
    def gates(self, q: torch.Tensor) -> torch.Tensor:
        """Which slots open at each position. q: (..., T, d) unit read queries."""
        opened = self.address(q) @ self.keys.t() > self.theta
        conditional = self.stage == 2
        if bool(conditional.any()):
            subject = (self.stage == 1).to(self.values.dtype)
            n_owner = int(self.owner.max()) + 1
            owner_of = F.one_hot(self.owner, n_owner).to(self.values.dtype) * subject[:, None]   # (K, owners)
            subject_open = (opened.to(self.values.dtype) @ owner_of) > 0                        # (..., T, owners)
            seen = subject_open.to(self.values.dtype).cumsum(dim=-2) > 0                        # opened at or before t
            opened = opened & (seen[..., self.owner] | ~conditional)
        return opened.to(self.values.dtype)

    def forward(self, q: torch.Tensor):
        if len(self) == 0:
            return None
        return self.gates(q) @ self.values

    # ----------------------------------------------------------------- writing and forgetting
    @torch.no_grad()
    def grow(self, keys: torch.Tensor, theta: torch.Tensor, owner: int, stage=0) -> torch.Tensor:
        start = len(self)
        stage = torch.as_tensor(stage, dtype=torch.long, device=keys.device).expand(len(keys))
        self.keys = torch.cat([self.keys, keys])
        self.theta = torch.cat([self.theta, theta])
        self.owner = torch.cat([self.owner, torch.full((len(keys),), owner, dtype=torch.long, device=keys.device)])
        self.stage = torch.cat([self.stage, stage])
        self.values = nn.Parameter(torch.cat([self.values.data, keys.new_zeros(len(keys), self.values.shape[1])]))
        return torch.arange(start, start + len(keys), device=keys.device)

    @torch.no_grad()
    def remove(self, owner: int) -> int:
        """Forget one memory exactly: drop its slots. Other memories' certificates stay valid."""
        keep = self.owner != owner
        removed = int((~keep).sum())
        self.keys, self.theta, self.owner = self.keys[keep], self.theta[keep], self.owner[keep]
        self.stage = self.stage[keep]
        self.values = nn.Parameter(self.values.data[keep])
        return removed

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """Accept a state with a different number of slots (after more writes, or a rollback)."""
        n = state_dict[prefix + "keys"].shape[0] if prefix + "keys" in state_dict else len(self)
        if prefix + "keys" in state_dict:
            self.context = state_dict[prefix + "keys"].shape[1] // self.mu.shape[0]
        if n != len(self) or self.keys.shape[1] != self.mu.shape[0] * self.context:
            dev = self.keys.device
            self.keys = torch.zeros(n, self.mu.shape[0] * self.context, device=dev)
            self.theta = torch.zeros(n, device=dev)
            self.owner = torch.zeros(n, dtype=torch.long, device=dev)
            self.stage = torch.zeros(n, dtype=torch.long, device=dev)
            self.values = nn.Parameter(torch.zeros(n, self.values.shape[1], device=dev))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
