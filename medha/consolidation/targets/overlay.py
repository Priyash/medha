"""Private overlay target: like sparse slots, but into one owner's deletable overlay."""

from __future__ import annotations

from ...cortex import SlotOverlay
from .sparse import SparseSlotTarget


class OverlayTarget(SparseSlotTarget):
    """Like SparseSlotTarget, but into one owner's private overlay; the shared cortex never changes."""

    def __init__(self, overlay: SlotOverlay, topt: int = 32):
        super().__init__(topt)
        self.overlay = overlay

    def extras(self):
        return [self.overlay]

    def tensor(self, model):
        return self.overlay.delta
