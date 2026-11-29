"""Where a write may change the model."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from ..cortex import LoRAAdapter, SlotOverlay, activate
from ..utils import continuation_batch
from .context import WriteContext
from .item import QueryRow


class ParameterTarget(ABC):
    default_lr: float = 1e-3

    def extras(self) -> list:
        """Fast weights that must be active on the student while writing."""
        return []

    @abstractmethod
    def parameters(self, model) -> list:
        ...

    def prepare(self, ctx: WriteContext, rows: list[QueryRow]) -> None:
        """Called once per write, before training (e.g. to choose memory slots)."""

    def mask_gradients(self) -> None:
        """Called after every backward pass."""

    @abstractmethod
    def changed_params(self, model) -> int:
        ...

    def report(self) -> dict:
        return {}


class FullTarget(ParameterTarget):
    """Every weight of the cortex (standard finetuning)."""

    default_lr = 1e-3

    def parameters(self, model):
        return list(model.parameters())

    def changed_params(self, model):
        return model.num_params()


class LoRATarget(ParameterTarget):
    """A persistent low-rank adapter on every linear layer."""

    default_lr = 3e-3

    def __init__(self, adapter: LoRAAdapter):
        self.adapter = adapter

    def extras(self):
        return [self.adapter]

    def parameters(self, model):
        return list(self.adapter.parameters())

    def changed_params(self, model):
        return self.adapter.size()


class SparseSlotTarget(ParameterTarget):
    """Only the few memory-layer slots this knowledge uses far more than background data does."""

    default_lr = 3e-2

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
            r.teacher_tokens if r.teacher_tokens is not None else tok.encode(r.answer) + [tok.eos] for r in rows])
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


class OverlayTarget(SparseSlotTarget):
    """Like SparseSlotTarget, but into one owner's private overlay; the shared cortex never changes."""

    def __init__(self, overlay: SlotOverlay, topt: int = 32):
        super().__init__(topt)
        self.overlay = overlay

    def extras(self):
        return [self.overlay]

    def tensor(self, model):
        return self.overlay.delta

