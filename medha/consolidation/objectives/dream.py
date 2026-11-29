"""Dream distillation: the frozen original model reads the memory in its context (teacher), and the
model without the context (student) learns to match its full next-token distribution, partly on its
own samples (on-policy).
"""

from __future__ import annotations

import torch

from ...cortex import activate
from ...utils import continuation_batch, kl_to_teacher
from ..context import WriteContext
from ..item import QueryRow, in_context
from .base import Objective


class DreamDistillation(Objective):
    def __init__(self, onpolicy_frac: float = 0.5, temperature: float = 1.0, max_new: int = 10):
        self.onpolicy_frac, self.temperature, self.max_new = onpolicy_frac, temperature, max_new

    def teacher_tokens(self, ctx: WriteContext, rows: list[QueryRow]) -> list[list[int]]:
        """The teacher's own answer with the memory in context: no labels needed."""
        return ctx.teacher_reader.generate([in_context(r.context, r.prompt) for r in rows],
                                           ctx.teacher_extras, 0.0, self.max_new)

    def loss(self, ctx, rows):
        missing = [i for i, r in enumerate(rows) if r.teacher_tokens is None]
        if missing:
            for i, toks in zip(missing, self.teacher_tokens(ctx, [rows[i] for i in missing])):
                rows[i].teacher_tokens = toks
        paths = [list(r.teacher_tokens) for r in rows]
        onpolicy = [i for i in range(len(rows)) if ctx.rng.random() < self.onpolicy_frac]
        if onpolicy:
            sampled = ctx.student.generate([rows[i].prompt for i in onpolicy], ctx.student_extras,
                                           self.temperature, self.max_new)
            for i, toks in zip(onpolicy, sampled):
                if toks:
                    paths[i] = toks
        sb = continuation_batch(ctx.model, [r.prompt for r in rows], paths)
        tb = continuation_batch(ctx.teacher, [in_context(r.context, r.prompt) for r in rows], paths)
        with torch.no_grad(), activate(ctx.teacher, *ctx.teacher_extras):
            t_rows = ctx.teacher(tb.inp)[tb.mask.bool()]
        with activate(ctx.model, *ctx.student_extras):
            s_rows = ctx.model(sb.inp)[sb.mask.bool()]
        n = min(len(s_rows), len(t_rows))
        return kl_to_teacher(s_rows[None, :n], t_rows[None, :n], torch.ones(1, n, device=ctx.device)).mean()
