"""Supervised finetuning on the memory's (question, answer) pairs."""

from __future__ import annotations

from ...cortex import activate
from ...utils import model_batch, per_sample_loss
from .base import Objective


class SupervisedObjective(Objective):
    def loss(self, ctx, rows):
        b = model_batch(ctx.model, [(r.prompt, r.answer) for r in rows])
        with activate(ctx.model, *ctx.student_extras):
            return per_sample_loss(ctx.model(b.inp), b.tgt, b.mask).mean()
