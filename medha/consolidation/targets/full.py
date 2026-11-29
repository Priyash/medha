"""Full finetuning: every weight may change (the naive baseline)."""

from __future__ import annotations

from .base import ParameterTarget


class FullTarget(ParameterTarget):
    """Every weight of the cortex (standard finetuning)."""

    default_lr = 1e-3

    def parameters(self, model):
        return list(model.parameters())

    def changed_params(self, model):
        return model.num_params()
