"""The slow cortex: a byte-level decoder-only transformer with one sparse memory layer.

- Elastic width: the same weights run at full, 1/2 or 1/4 feed-forward width (MatFormer-style),
  so one model can serve a phone, a laptop and a server.
- Thinking passes: optional extra passes over the same blocks with the question re-injected
  (recurrent depth, as in TRM), a silent "latent thought loop".
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...config import CortexConfig
from ...tokenizer import ByteTokenizer
from ..backbone import Backbone
from ..layers import ActiveSet, RMSNorm, Rotary
from .block import TransformerBlock


class Cortex(Backbone):
    tokenizer = ByteTokenizer()

    def __init__(self, cfg: CortexConfig):
        super().__init__()
        self.cfg = cfg
        self.active = ActiveSet()
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.emb.weight, std=0.02)
        mem_at = cfg.n_layer // 2 if cfg.mem_layer < 0 else cfg.mem_layer
        self.blocks = nn.ModuleList(
            TransformerBlock(cfg, i, self.active, has_memory=(cfg.mem_slots > 0 and i == mem_at))
            for i in range(cfg.n_layer)
        )
        self.norm = RMSNorm(cfg.d_model)
        cos, sin = Rotary.tables(cfg.max_len, cfg.d_model // cfg.n_head, cfg.rope_base)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    @property
    def device(self):
        return self.emb.weight.device

    # ----------------------------------------------------------------- compute
    def forward(self, idx, width: float = 1.0, think_steps: int = 1):
        x0 = self.emb(idx)
        x = x0
        for step in range(think_steps):
            if step > 0:
                x = x + x0  # re-inject the question on every extra thinking pass
            for block in self.blocks:
                x = block(x, self.cos, self.sin, width)
        return F.linear(self.norm(x), self.emb.weight)  # tied output head

    # ----------------------------------------------------------------- persistence
    def save(self, path: str | Path, **extra):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": self.state_dict(), "config": self.cfg.to_dict(), **extra}, path)

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu"):
        ckpt = torch.load(path, map_location=device, weights_only=True)  # never unpickle code
        model = cls(CortexConfig(**ckpt["config"])).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        return model, ckpt
