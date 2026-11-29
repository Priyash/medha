"""Experiment: can a model keep writing new facts into its weights without forgetting?

Protocol, in the spirit of O'Neill et al. (2026) "Can a Language Model Learn Facts Continually in
Its Weights?": start from one pretrained cortex and write N invented facts one at a time. After
every few writes, measure
  retention  : closed-book recall of every fact written so far (all three question forms)
  first10    : recall of the first 10 facts (long-term memory)
  plasticity : recall of each fact right after it was written
  background : recall of the 300 facts the model already knew (damage to old knowledge)
  reading    : the model's ability to read a fact from its context (damage to a skill)
Every method gets the same facts, the same step budget per write and the same drift anchor.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

import torch

from ..consolidation import Writer
from ..cortex import load_backbone
from ..inference import Decoder
from ..world import FactWorld
from .methods import method_config


@dataclass
class StreamResult:
    method: str
    seed: int
    config: dict
    base: dict
    curve: list = field(default_factory=list)
    plasticity: float = 0.0
    params_changed: int = 0
    params_total: int = 0

    @property
    def final(self) -> dict:
        return self.curve[-1]

    def to_dict(self) -> dict:
        return {"method": self.method, "seed": self.seed, "config": self.config, "base": self.base,
                "curve": self.curve, "final": self.final, "plasticity": self.plasticity,
                "params_changed": self.params_changed, "params_total": self.params_total}


class FactStreamExperiment:
    def __init__(self, base_checkpoint: str, n_writes: int = 40, eval_every: int = 5, device: str = "cpu",
                 held_out_probes: bool = True, unseen_template: int | None = None):
        """held_out_probes: the 100 background facts used to measure damage are kept out of the drift anchor,
        so "background kept" measures protection of knowledge no method was shown while writing.
        unseen_template: write facts with the other question forms only, and report recall of every written
        fact in this form as "paraphrase" (does the knowledge generalise beyond the phrasings written?)."""
        self.base_checkpoint, self.n_writes, self.eval_every, self.device = base_checkpoint, n_writes, eval_every, device
        self.held_out_probes, self.unseen_template = held_out_probes, unseen_template

    def run(self, method: str, seed: int = 0, **overrides) -> StreamResult:
        cfg = method_config(method, **overrides)
        torch.manual_seed(seed)
        model, ckpt = load_backbone(self.base_checkpoint, self.device)
        world = FactWorld(seed=ckpt.get("world_seed", 0))
        world.rng = random.Random(10_000 + seed)
        items = [world.item(*world.new_fact()) for _ in range(self.n_writes)]
        unseen = []
        if self.unseen_template is not None:
            unseen = [it.queries[self.unseen_template] for it in items]
            for it in items:
                it.queries = [q for t, q in enumerate(it.queries) if t != self.unseen_template]

        probe_closed = world.background_closed(100)
        probe_reading = world.background_reading(random.Random(77), 200)
        known = world.background_closed()
        if self.held_out_probes:
            known = [q for q in known if q not in set(probe_closed)]
        anchor = random.Random(6 + seed).sample(known, min(300, len(known))) + \
            world.background_reading(random.Random(5 + seed), 300)

        writer = Writer.build(cfg, model, background=anchor)
        extras = writer.extras()
        reader = Decoder(model)
        rng = random.Random(1000 + seed)
        protocol = {"held_out_probes": self.held_out_probes, "unseen_template": self.unseen_template}
        result = StreamResult(method, seed, cfg.to_dict() | protocol, base={
            "background": reader.evaluate(probe_closed, extras), "reading": reader.evaluate(probe_reading, extras)})

        plasticity, t0 = [], time.time()
        for i, item in enumerate(items):
            writer.write(model, [item], replay_pool=items[:i], rng=rng)
            plasticity.append(reader.evaluate(item.queries, extras))
            if (i + 1) % self.eval_every == 0 or i + 1 == len(items):
                written = [q for x in items[: i + 1] for q in x.queries]
                result.curve.append({
                    "writes": i + 1,
                    "retention": reader.evaluate(written, extras),
                    "first10": reader.evaluate([q for x in items[:10] for q in x.queries], extras),
                    "background": reader.evaluate(probe_closed, extras),
                    "reading": reader.evaluate(probe_reading, extras),
                    "seconds": round(time.time() - t0, 1),
                })
                if unseen:
                    result.curve[-1]["paraphrase"] = reader.evaluate(unseen[: i + 1], extras)
        result.plasticity = sum(plasticity) / len(plasticity)
        result.params_changed = writer.target.changed_params(model)
        result.params_total = model.num_params()
        return result
