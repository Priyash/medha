"""Where a write may change the model.

    base.py        ParameterTarget: the interface
    full.py        FullTarget: every weight (naive baseline)
    lora.py        LoRATarget: a low-rank adapter
    sparse.py      SparseSlotTarget: TF-IDF-selected memory slots (Sparse Memory Finetuning)
    overlay.py     OverlayTarget: one owner's private overlay
    certified.py   CertifiedSlotTarget: certified pattern-separated side slots (Medha's default)
"""

from .base import ParameterTarget
from .certified import CertifiedSlotTarget
from .full import FullTarget
from .lora import LoRATarget
from .overlay import OverlayTarget
from .sparse import SparseSlotTarget

__all__ = ["ParameterTarget", "FullTarget", "LoRATarget", "SparseSlotTarget", "OverlayTarget", "CertifiedSlotTarget"]
