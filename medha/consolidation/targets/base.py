"""The interface every write target implements: which parameters a write may change, and how."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..context import WriteContext
from ..item import QueryRow


class ParameterTarget(ABC):
    default_lr: float = 1e-3

    def extras(self) -> list:
        """Fast weights that must be active on the student while writing."""
        return []

    @abstractmethod
    def parameters(self, model) -> list:
        ...

    def prepare(self, ctx: WriteContext, rows: list[QueryRow]) -> None:
        """Called once per write, before training (e.g. to choose memory slots)."""

    def mask_gradients(self) -> None:
        """Called after every backward pass."""

    def extra_loss(self, ctx: WriteContext):
        """An optional loss the target adds to every step (None = nothing)."""
        return None

    @abstractmethod
    def changed_params(self, model) -> int:
        ...

    def report(self) -> dict:
        return {}
