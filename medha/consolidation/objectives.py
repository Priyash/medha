"""How a write teaches the model.

SupervisedObjective: cross-entropy on the given answers (standard finetuning).

DreamDistillation: the frozen pre-write model *reading the memory in its context* is the
teacher; the model *without* the context is the student, trained to match the teacher's full
next-token distribution. Part of each batch follows the student's own sampled answers
(on-policy). Rationale: forgetting tracks how far an update moves the model's own distribution,
and on-policy updates move it least (RL's Razor, Shenfeld et al. 2025); a model conditioned on a
demonstration is a teacher close to the model itself (SDFT, Shenfeld et al. 2026).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from ..cortex import activate
from ..utils import continuation_batch, kl_to_teacher, model_batch, per_sample_loss
from .context import WriteContext
from .item import QueryRow, in_context


class Objective(ABC):
    @abstractmethod
    def loss(self, ctx: WriteContext, rows: list[QueryRow]) -> torch.Tensor:
        ...


class SupervisedObjective(Objective):
    def loss(self, ctx, rows):
        b = model_batch(ctx.model, [(r.prompt, r.answer) for r in rows])
        with activate(ctx.model, *ctx.student_extras):
            return per_sample_loss(ctx.model(b.inp), b.tgt, b.mask).mean()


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
