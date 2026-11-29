"""LoRA target: a write trains a low-rank adapter on top of the frozen cortex."""

from __future__ import annotations

from ...cortex import LoRAAdapter
from .base import ParameterTarget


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
