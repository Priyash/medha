"""Sparse memory finetuning: a write trains only the memory slots most specific to the new knowledge
(TF-IDF against background usage; Lin et al. 2025, arXiv 2510.15103).
"""

from __future__ import annotations

import torch

from ...cortex import activate
from ...utils import answer_ids, continuation_batch
from .base import ParameterTarget


class SparseSlotTarget(ParameterTarget):
    """Only the few memory-layer slots this knowledge uses far more than background data does."""

    default_lr = 1.0  # Adam on slot values needs a high rate (tuned on seed 99; SMF also uses one)

    def __init__(self, topt: int = 32):
        self.topt = topt
        self.touched: set[int] = set()
        self._mask = None
        self._tensor = None
        self._last = []

    def tensor(self, model) -> torch.nn.Parameter:
        return model.memory.values

    def parameters(self, model):
        self._tensor = self.tensor(model)
        return [self._tensor]

    def prepare(self, ctx, rows):
        model = ctx.model
        if model.memory is None:
            raise ValueError("sparse targets need a cortex with a memory layer")
        tok = model.tokenizer
        b = continuation_batch(model, [r.prompt for r in rows], [
            r.teacher_tokens if r.teacher_tokens is not None else answer_ids(tok, r.answer) for r in rows])
        with torch.no_grad(), model.record_slots() as mem, activate(model, *ctx.student_extras):
            model(b.inp)
            chosen = mem.select_slots(mem.last_idx, b.mask, self.topt)
        self._mask = torch.zeros(mem.n_slots, 1, device=ctx.device)
        self._mask[chosen] = 1.0
        self._last = chosen.tolist()
        self.touched.update(self._last)

    def mask_gradients(self):
        if self._tensor is not None and self._tensor.grad is not None:
            self._tensor.grad.mul_(self._mask)

    def changed_params(self, model):
        return len(self.touched) * model.cfg.d_model

    def report(self):
        return {"slots": len(self._last)}
