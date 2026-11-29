"""No rehearsal."""

from __future__ import annotations

from .base import ReplayPolicy


class NoReplay(ReplayPolicy):
    def candidates(self, ctx, pool):
        return []
