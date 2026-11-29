"""Our own byte-level decoder-only transformer: the fast test bench for every mechanism.

    block.py   one block: attention, SwiGLU feed-forward, optional memory layer
    model.py   Cortex: the whole model (elastic width, optional thinking passes, save/load)
"""

from .block import TransformerBlock
from .model import Cortex

__all__ = ["Cortex", "TransformerBlock"]
