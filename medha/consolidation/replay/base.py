"""Which earlier memories to rehearse while writing a new one: the interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..context import WriteContext
from ..item import Item


class ReplayPolicy(ABC):
    @abstractmethod
    def candidates(self, ctx: WriteContext, pool: list[Item]) -> list[Item]:
        ...
