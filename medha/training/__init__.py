"""Training before deployment.

    pretrain.py   Pretrainer: the whole cortex from scratch, or only a retrofitted memory layer
"""

from .pretrain import Pretrainer

__all__ = ["Pretrainer"]
