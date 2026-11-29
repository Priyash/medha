"""Fast weights: changes on top of the shared cortex that can be switched on or off.

    lora.py         LoRAAdapter: a low-rank change to every linear layer
    overlay.py      SlotOverlay: one owner's private, deletable change to the memory slots
    activation.py   activate(model, *items): switch them on for a block of code
"""

from .activation import activate
from .lora import LoRAAdapter
from .overlay import SlotOverlay

__all__ = ["LoRAAdapter", "SlotOverlay", "activate"]
