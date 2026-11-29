"""The interface every write objective implements: the loss that puts a memory into the target."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from ..context import WriteContext
from ..item import QueryRow


class Objective(ABC):
    @abstractmethod
    def loss(self, ctx: WriteContext, rows: list[QueryRow]) -> torch.Tensor:
        ...
