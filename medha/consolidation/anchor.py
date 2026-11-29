"""The drift budget: keep the model's answers on background prompts close to the pre-write model."""

from __future__ import annotations

import torch

from ..cortex import activate
from ..utils import kl_to_teacher, model_batch
from .context import WriteContext


class DriftAnchor:
    def __init__(self, background: list, weight: float = 1.0, batch: int = 16):
        self.background, self.weight, self.batch = list(background), weight, batch

    def loss(self, ctx: WriteContext) -> torch.Tensor:
        pairs = ctx.rng.sample(self.background, min(self.batch, len(self.background)))
        b = model_batch(ctx.model, pairs)
        with torch.no_grad(), activate(ctx.teacher, *ctx.teacher_extras):
            t_logits = ctx.teacher(b.inp)
        with activate(ctx.model, *ctx.student_extras):
            s_logits = ctx.model(b.inp)
        return self.weight * kl_to_teacher(s_logits, t_logits, b.mask).mean()
