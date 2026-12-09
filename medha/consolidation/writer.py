"""A Writer performs one consolidation: target x objective x replay x drift anchor."""

from __future__ import annotations

import copy
import random

import torch

from ..config import WriteConfig
from ..cortex import Cortex, LoRAAdapter, SlotOverlay
from ..utils import TrainOnly
from .anchor import DriftAnchor
from .context import WriteContext
from .item import Item, QueryRow
from .objectives import DreamDistillation, Objective, SupervisedObjective
from .replay import NoReplay, RandomReplay, ReplayPolicy, WeakestFirstReplay
from .targets import (
    CertifiedSlotTarget,
    FullTarget,
    LoRATarget,
    OverlayTarget,
    ParameterTarget,
    SparseSlotTarget,
)


class Writer:
    def __init__(self, cfg: WriteConfig, target: ParameterTarget, objective: Objective,
                 replay: ReplayPolicy, anchor: DriftAnchor | None = None, original: Cortex | None = None):
        self.cfg, self.target, self.objective, self.replay, self.anchor = cfg, target, objective, replay, anchor
        self.original = original.eval() if original is not None else None

    @classmethod
    def build(cls, cfg: WriteConfig, model: Cortex | None = None, background=(),
              adapter: LoRAAdapter | None = None, overlay: SlotOverlay | None = None,
              original: Cortex | None = None) -> "Writer":
        if cfg.target == "full":
            target = FullTarget()
        elif cfg.target == "lora":
            target = LoRATarget(adapter if adapter is not None else LoRAAdapter(model, cfg.lora_rank))
        elif cfg.target == "sparse":
            target = SparseSlotTarget(cfg.topt)
        elif cfg.target == "certified":
            target = CertifiedSlotTarget(background, cfg.cps_delta, cfg.cps_siblings, cfg.cps_cover,
                                         cfg.cps_conjunctive, cfg.cps_floor, cfg.cps_context,
                                         key=cfg.cps_key, subject_floor=cfg.cps_subject_floor)
        elif cfg.target == "overlay":
            if overlay is None:
                raise ValueError("target='overlay' needs a SlotOverlay")
            target = OverlayTarget(overlay, cfg.topt)
        else:
            raise ValueError(f"unknown target {cfg.target!r}")
        if cfg.objective == "supervised":
            objective = SupervisedObjective()
        elif cfg.objective == "dream":
            objective = DreamDistillation(cfg.onpolicy_frac, cfg.temperature, cfg.max_new)
        else:
            raise ValueError(f"unknown objective {cfg.objective!r}")
        replay = {"none": NoReplay(), "random": RandomReplay(),
                  "weakest": WeakestFirstReplay(cfg.replay_candidates)}[cfg.replay]
        anchor = DriftAnchor(background, cfg.anchor_weight, cfg.anchor_batch) if background and cfg.anchor_weight > 0 else None
        if cfg.teacher == "original" and original is None and model is not None:
            original = model.frozen_copy()
        return cls(cfg, target, objective, replay, anchor, original if cfg.teacher == "original" else None)

    def extras(self) -> list:
        return self.target.extras()

    def write(self, model: Cortex, items: list[Item], replay_pool=(), extras=(), rng=None) -> dict:
        """Write `items` into the target. `extras` are other fast weights kept active and frozen."""
        cfg = self.cfg
        rng = rng or random.Random(0)
        student_extras = [e for e in extras if e is not None] + self.target.extras()
        if self.original is not None:  # the frozen original reads memories in context; it carries no fast weights
            teacher, teacher_extras = self.original, []
        else:
            teacher, teacher_extras = model.frozen_copy(), [copy.deepcopy(e) for e in student_extras]
        ctx = WriteContext(model=model, teacher=teacher, student_extras=student_extras,
                           teacher_extras=teacher_extras, cfg=cfg, rng=rng)
        rows = [QueryRow(it.context, p, a, subject=getattr(it, "subject", None)) for it in items for p, a in it.queries]
        if isinstance(self.objective, DreamDistillation):
            for r, toks in zip(rows, self.objective.teacher_tokens(ctx, rows)):
                r.teacher_tokens = toks
        self.target.prepare(ctx, rows)
        params = self.target.parameters(model)
        if not any(p.numel() for p in params):  # nothing trainable (e.g. no slot could be certified)
            return dict(self.target.report(), steps=0)
        opt = torch.optim.Adam(params, lr=cfg.lr or self.target.default_lr)
        candidates = self.replay.candidates(ctx, list(replay_pool))
        frozen_extras = [p for e in student_extras for p in e.parameters() if all(p is not q for q in params)]
        report = dict(self.target.report())
        model.train()
        with TrainOnly(model, params):
            flags = [(p, p.requires_grad) for p in frozen_extras]
            for p, _ in flags:
                p.requires_grad_(False)
            try:
                for step in range(max(cfg.steps, cfg.max_steps)):
                    if step >= cfg.steps and step % 5 == 0 and self._learned(ctx, items):
                        break
                    batch = [QueryRow(r.context, r.prompt, r.answer, r.teacher_tokens, r.subject)
                             for r in rows for _ in range(cfg.samples_per_query)]
                    for item in rng.sample(candidates, min(cfg.replay_items, len(candidates))) if candidates else []:
                        p, a = rng.choice(item.queries)
                        batch.append(QueryRow(item.context, p, a))
                    loss_new = self.objective.loss(ctx, batch)
                    loss = loss_new + (self.anchor.loss(ctx) if self.anchor is not None else 0.0)
                    extra = self.target.extra_loss(ctx)
                    if extra is not None:
                        loss = loss + extra
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    self.target.mask_gradients()
                    torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
                    opt.step()
                    if step == 0:
                        report["loss_first"] = float(loss_new.detach())
                report["loss_last"] = float(loss_new.detach())
            finally:
                for p, flag in flags:
                    p.requires_grad_(flag)
        model.eval()
        report["steps"] = step + 1 if cfg.steps else 0
        return report

    @staticmethod
    def _learned(ctx, items) -> bool:
        was = ctx.model.training
        ctx.model.eval()
        ok = ctx.student.evaluate([q for it in items for q in it.queries], ctx.student_extras) == 1.0
        ctx.model.train(was)
        return ok
