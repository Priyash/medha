"""Where a write may change the model."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn.functional as F

from ..cortex import LoRAAdapter, SlotOverlay, activate
from ..utils import continuation_batch
from .context import WriteContext
from .item import QueryRow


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

    @abstractmethod
    def changed_params(self, model) -> int:
        ...

    def report(self) -> dict:
        return {}


class FullTarget(ParameterTarget):
    """Every weight of the cortex (standard finetuning)."""

    default_lr = 1e-3

    def parameters(self, model):
        return list(model.parameters())

    def changed_params(self, model):
        return model.num_params()


class LoRATarget(ParameterTarget):
    """A persistent low-rank adapter on every linear layer."""

    default_lr = 3e-3

    def __init__(self, adapter: LoRAAdapter):
        self.adapter = adapter

    def extras(self):
        return [self.adapter]

    def parameters(self, model):
        return list(self.adapter.parameters())

    def changed_params(self, model):
        return self.adapter.size()


class SparseSlotTarget(ParameterTarget):
    """Only the few memory-layer slots this knowledge uses far more than background data does."""

    default_lr = 1.0  # Adam on slot values needs a high rate (tuned on seed 99; SMF also uses one)

    def __init__(self, topt: int = 32):
        self.topt = topt
        self.touched: set[int] = set()
        self._mask = None
        self._tensor = None
        self._last = []

    def tensor(self, model) -> torch.nn.Parameter:
        return model.memory.values

    def parameters(self, model):
        self._tensor = self.tensor(model)
        return [self._tensor]

    def prepare(self, ctx, rows):
        model = ctx.model
        if model.memory is None:
            raise ValueError("sparse targets need a cortex with a memory layer")
        tok = model.tokenizer
        b = continuation_batch(model, [r.prompt for r in rows], [
            r.teacher_tokens if r.teacher_tokens is not None else tok.encode(r.answer) + [tok.eos] for r in rows])
        with torch.no_grad(), model.record_slots() as mem, activate(model, *ctx.student_extras):
            model(b.inp)
            chosen = mem.select_slots(mem.last_idx, b.mask, self.topt)
        self._mask = torch.zeros(mem.n_slots, 1, device=ctx.device)
        self._mask[chosen] = 1.0
        self._last = chosen.tolist()
        self.touched.update(self._last)

    def mask_gradients(self):
        if self._tensor is not None and self._tensor.grad is not None:
            self._tensor.grad.mul_(self._mask)

    def changed_params(self, model):
        return len(self.touched) * model.cfg.d_model

    def report(self):
        return {"slots": len(self._last)}


class OverlayTarget(SparseSlotTarget):
    """Like SparseSlotTarget, but into one owner's private overlay; the shared cortex never changes."""

    def __init__(self, overlay: SlotOverlay, topt: int = 32):
        super().__init__(topt)
        self.overlay = overlay

    def extras(self):
        return [self.overlay]

    def tensor(self, model):
        return self.overlay.delta



class IsolatedSlotTarget(SparseSlotTarget):
    """Exact non-interference writes into freshly appended slots (research lead "EDN", research/LOG.md).

    With hard top-k reads, a slot changes a query's output only if the slot is in that query's
    top-k, and read queries do not depend on the memory's contents. So each write:
      1. starts from the new memory's own read queries at its answer positions,
      2. optimises each key so that its own query still reads it (cosine above that query's k-th best)
         while no *preserved* query would (for every query in the bank of background prompts and
         earlier memories: cosine below its k-th best minus a margin). Raw queries are far too
         similar across facts for this (they encode template and position more than subject), but
         an optimised key in d dimensions can satisfy thousands of constraints,
      3. appends only keys that pass the exact check as new slots with zero values, and trains only their values.
    Every preserved prompt then computes exactly what it computed before: no replay needed, and the
    memory grows instead of overwriting. Paraphrases never seen by the bank are not protected exactly.
    """

    default_lr = 1.0

    def __init__(self, background=(), margin: float = 0.02, dedupe: float = 0.98, max_new: int = 64,
                 own_margin: float = 0.05, key_steps: int = 400):
        super().__init__(topt=0)
        self.background = list(background)
        self.margin, self.dedupe, self.max_new = margin, dedupe, max_new
        self.own_margin, self.key_steps = own_margin, key_steps
        self.bank: torch.Tensor | None = None  # unit read queries that must never read a new slot
        self.stats: dict = {}

    @staticmethod
    def _read_queries(model, prompts, continuations, extras):
        b = continuation_batch(model, prompts, continuations)
        with torch.no_grad(), model.record_slots() as mem, activate(model, *extras):
            model(b.inp)
        return mem.last_q, b.inp != model.tokenizer.pad, b.mask.bool()

    def _bank_add(self, q: torch.Tensor):
        self.bank = q if self.bank is None else torch.cat([self.bank, q])

    def prepare(self, ctx, rows):
        model = ctx.model
        mem, tok = model.memory, model.tokenizer
        if mem is None:
            raise ValueError("isolated targets need a cortex with a memory layer")
        if self.bank is None:
            for i in range(0, len(self.background), 256):
                chunk = self.background[i:i + 256]
                q, valid, _ = self._read_queries(model, [p for p, _ in chunk],
                                                 [tok.encode(a) + [tok.eos] for _, a in chunk], ctx.student_extras)
                self._bank_add(q[valid])
        conts = [r.teacher_tokens if r.teacher_tokens is not None else tok.encode(r.answer) + [tok.eos] for r in rows]
        q, valid, answer = self._read_queries(model, [r.prompt for r in rows], conts, ctx.student_extras)
        keys = []
        for v in q[answer]:
            if all(float(v @ k) < self.dedupe for k in keys):
                keys.append(v)
        own = torch.stack(keys) if keys else q.new_zeros(0, q.shape[-1])
        kth = mem.kth_cosine(self.bank)
        cand = self.separate(own, mem.kth_cosine(own), kth) if len(own) else own
        if len(cand):
            safe = ((self.bank @ cand.t()) < (kth - self.margin / 2)[:, None]).all(0)  # exact check, small slack
            safe &= (own * cand).sum(-1) > mem.kth_cosine(own)
        else:
            safe = cand.new_zeros(0).bool()
        chosen_keys = cand[safe][: self.max_new]
        new = mem.grow(chosen_keys) if len(chosen_keys) else torch.zeros(0, dtype=torch.long, device=ctx.device)
        self._mask = torch.zeros(mem.n_slots, 1, device=ctx.device)
        self._mask[new] = 1.0
        self._last = new.tolist()
        self.touched.update(self._last)
        self._bank_add(q[valid])  # this memory is preserved from now on
        self.stats = {"candidates": len(cand), "allocated": len(chosen_keys), "bank": int(self.bank.shape[0]),
                      "slots": mem.n_slots}

    @torch.enable_grad()
    def separate(self, own: torch.Tensor, own_kth: torch.Tensor, bank_kth: torch.Tensor) -> torch.Tensor:
        """Unit keys read by their own query and by no bank query (hinge losses, Adam on the sphere)."""
        k = own.clone().requires_grad_(True)
        opt = torch.optim.Adam([k], lr=0.05)
        bank = self.bank
        for _ in range(self.key_steps):
            ku = F.normalize(k, dim=-1)
            reach = F.relu(own_kth + self.own_margin - (own * ku).sum(-1)).sum()
            leak = F.relu(bank @ ku.t() - (bank_kth - self.margin)[:, None]).sum()
            if leak.item() == 0 and reach.item() == 0:
                break
            opt.zero_grad()
            (10 * reach + leak).backward()
            opt.step()
        return F.normalize(k.detach(), dim=-1)

    def changed_params(self, model):
        return len(self.touched) * model.cfg.d_model * 2  # new keys and values

    def report(self):
        return dict(self.stats)
