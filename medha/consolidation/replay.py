"""Which earlier memories to rehearse while writing a new one."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from .context import WriteContext
from .item import Item


class ReplayPolicy(ABC):
    @abstractmethod
    def candidates(self, ctx: WriteContext, pool: list[Item]) -> list[Item]:
        ...


class NoReplay(ReplayPolicy):
    def candidates(self, ctx, pool):
        return []


class RandomReplay(ReplayPolicy):
    def candidates(self, ctx, pool):
        return list(pool)


class WeakestFirstReplay(ReplayPolicy):
    """Metacognitive replay: rehearse the memories the model is currently least sure of."""

    def __init__(self, n: int = 8):
        self.n = n

    def candidates(self, ctx, pool):
        if len(pool) <= self.n:
            return list(pool)
        pairs, owner = [], []
        for j, item in enumerate(pool):
            for q in item.queries:
                pairs.append(q)
                owner.append(j)
        loss = ctx.student.losses(pairs, ctx.student_extras)
        score = torch.zeros(len(pool))
        score.index_add_(0, torch.tensor(owner), loss.cpu())
        return [pool[j] for j in score.topk(self.n).indices.tolist()]
