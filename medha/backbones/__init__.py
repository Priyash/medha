"""Cortex backbones beyond our own small transformer: pretrained billion-parameter bases."""

from .pretrained import PretrainedConfig, PretrainedCortex, decoder_layers
from .registry import BASES, BaseModel
from .tokenizer import HFTokenizer

__all__ = ["PretrainedCortex", "PretrainedConfig", "HFTokenizer", "decoder_layers", "BASES", "BaseModel"]


def load_backbone(path, device: str = "cpu"):
    """Load any saved cortex: our own transformer or a retrofitted pretrained base. Returns (model, ckpt)."""
    import torch

    from ..cortex import Cortex

    kind = torch.load(path, map_location="cpu", weights_only=False).get("backbone", "cortex")
    return (PretrainedCortex if kind == "pretrained" else Cortex).load(path, device)


__all__.append("load_backbone")
