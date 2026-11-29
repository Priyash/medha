"""Rehearse earlier memories chosen uniformly at random."""

from __future__ import annotations

from .base import ReplayPolicy


class RandomReplay(ReplayPolicy):
    def candidates(self, ctx, pool):
        return list(pool)
