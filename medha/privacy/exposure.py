"""Exposure test (Carlini et al. 2019, "The Secret Sharer").

Rank a secret among candidate answers by the model's log-probability. Exposure = log2(#candidates)
- log2(rank): 0 means the secret looks no more likely than anything else, log2(N) means the model
clearly knows it.
"""

from __future__ import annotations

import math

import torch

from ..cortex import activate
from ..utils import model_batch


class ExposureTest:
    def __init__(self, model):
        self.model = model

    @torch.no_grad()
    def log_probs(self, prompt: str, candidates: list[str], extras=()) -> list[float]:
        b = model_batch(self.model, [(prompt, c) for c in candidates])
        with activate(self.model, *extras):
            logp = torch.log_softmax(self.model(b.inp), -1)
        tok = logp.gather(-1, b.tgt.unsqueeze(-1)).squeeze(-1)
        return (tok * b.mask).sum(1).tolist()

    def exposure(self, prompt: str, secret: str, candidates: list[str], extras=()) -> float:
        pool = list(dict.fromkeys([secret] + list(candidates)))
        scores = self.log_probs(prompt, pool, extras)
        rank = 1 + sum(s > scores[0] for s in scores[1:])
        return math.log2(len(pool)) - math.log2(rank)
