"""Pretraining: the whole cortex from scratch, or only a retrofitted memory layer on a frozen pretrained base."""

from __future__ import annotations

import math
import random
import time
from contextlib import nullcontext
from typing import Callable

import torch

from ..cortex import Backbone
from ..utils import model_batch, per_sample_loss


class Pretrainer:
    """Trains a cortex on (prompt, answer) pairs drawn from `sampler(rng, n)`.

    elastic: extra feed-forward widths trained jointly (MatFormer-style), e.g. (0.5, 0.25), so the
             same weights also run on smaller devices.
    background_from: over the last part of training, record which memory slots ordinary data uses;
             consolidation later writes into the slots that are specific to new knowledge.
    """

    def __init__(self, model: Backbone, sampler: Callable, batch: int = 64, lr: float = 3e-3, warmup: int = 100,
                 elastic: tuple = (), background_from: float = 0.8, seed: int = 0,
                 slot_noise: float = 1.0, balance_weight: float = 0.01):
        self.model, self.sampler, self.batch = model, sampler, batch
        self.lr, self.warmup, self.elastic, self.background_from = lr, warmup, elastic, background_from
        self.slot_noise, self.balance_weight = slot_noise, balance_weight
        self.rng = random.Random(seed)

    def run(self, steps: int, log_every: int = 0) -> Backbone:
        model = self.model
        params = [p for p in model.parameters() if p.requires_grad]  # a frozen pretrained base stays out
        opt = torch.optim.AdamW(params, lr=self.lr, betas=(0.9, 0.95), weight_decay=0.0)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / self.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
        mem, t0 = model.memory, time.time()
        model.train()
        for step in range(steps):
            pairs = self.sampler(self.rng, self.batch)
            b = model_batch(model, pairs)
            record = mem is not None and step >= int(self.background_from * steps)
            if mem is not None:  # keep slots diverse: noisy routing early, load balancing throughout
                mem.explore = 0.0 if record else self.slot_noise * (1 - step / steps)
                mem.balance = self.balance_weight > 0
            with model.record_slots() if record else nullcontext():
                loss = per_sample_loss(model(b.inp), b.tgt, b.mask).mean()
                if record:
                    mem.add_background(mem.last_idx, b.mask)
            if mem is not None and mem.aux_loss is not None:
                loss = loss + self.balance_weight * mem.aux_loss
            for width in self.elastic:
                loss = loss + per_sample_loss(model(b.inp, width=width), b.tgt, b.mask).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            if log_every and (step + 1) % log_every == 0:
                print(f"step {step + 1:5d}  loss {loss.item():.3f}  {time.time() - t0:.0f}s", flush=True)
        if mem is not None:
            mem.explore, mem.balance, mem.aux_loss = 0.0, False, None
        model.eval()
        return model
