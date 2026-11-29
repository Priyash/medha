"""Load any saved cortex: our own transformer or a retrofitted pretrained base."""

from __future__ import annotations

import torch


def load_backbone(path, device: str = "cpu"):
    """Returns (model, checkpoint dict)."""
    from .pretrained import PretrainedCortex
    from .transformer import Cortex

    kind = torch.load(path, map_location="cpu", weights_only=False).get("backbone", "cortex")
    return (PretrainedCortex if kind == "pretrained" else Cortex).load(path, device)
