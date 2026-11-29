"""The cortex: Medha's slow, shared weights, and the fast weights that sit on top of them.

    backbone.py      Backbone: the interface the rest of Medha uses (any cortex implements it)
    layers.py        shared building blocks: RMSNorm, rotary embeddings, LoRA-ready linear layers
    transformer/     our own small byte-level transformer (the test bench)
    pretrained/      a pretrained Hugging Face model (Gemma 4, Qwen3, ...) with a retrofitted memory layer
    memory/          the sparse memory layer and its certified side slots: where sleep writes go
    fast_weights/    LoRA adapters and private per-owner slot overlays, switched on per request
"""

from .backbone import Backbone
from .fast_weights import LoRAAdapter, SlotOverlay, activate
from .layers import ActiveSet, AdaptiveLinear, RMSNorm, Rotary
from .loading import load_backbone
from .memory import SideSlots, SparseMemoryLayer
from .transformer import Cortex, TransformerBlock

__all__ = [
    "Backbone", "Cortex", "TransformerBlock", "SparseMemoryLayer", "SideSlots", "LoRAAdapter", "SlotOverlay",
    "activate", "ActiveSet", "AdaptiveLinear", "RMSNorm", "Rotary", "load_backbone",
]
