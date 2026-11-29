"""Switching fast weights (LoRA adapters, slot overlays) on and off around a computation."""

from __future__ import annotations

from contextlib import contextmanager

from .lora import LoRAAdapter
from .overlay import SlotOverlay


@contextmanager
def activate(model, *items):
    """Switch on the given LoRA adapters and slot overlays for the duration of the block."""
    items = [i for i in items if i is not None]
    prev = (model.active.adapters, model.active.overlays)
    model.active.adapters = [i for i in items if isinstance(i, LoRAAdapter)]
    model.active.overlays = [i for i in items if isinstance(i, SlotOverlay)]
    try:
        yield
    finally:
        model.active.adapters, model.active.overlays = prev
