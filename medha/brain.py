"""Medha: the brain that ties every component together.

Wake (instant, no weight change)
  remember(item, owner, shareable, source) -> stores an episode in the hippocampus
  recall(prompt, owner)                    -> answers from weights, or by reading the best-matching
                                              memory into context; abstains when unsure
Sleep (offline)
  sleep() -> dream-distils new shared episodes into sparse cortex slots and new private episodes
             into each owner's private overlay, then runs the gate: recall of older memories,
             background knowledge and the frozen test suite must hold, or everything rolls back.
Privacy
  forget(owner) -> deletes the owner's shard and overlay. The shared cortex never trained on their
                   private episodes, so this deletion is exact.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

import torch

from .config import BrainConfig
from .consolidation import Item, Writer, in_context
from .cortex import Cortex, SlotOverlay
from .hippocampus import Episode, EpisodicStore, NgramRetriever
from .inference import Decoder
from .privacy import Redactor
from .safety import TestSuite, VersionStore


@dataclass
class Answer:
    text: str
    confidence: float
    source: str  # "weights" | "memory" | "abstain"
    episode: int | None = None


@dataclass
class SleepReport:
    committed: bool
    version: int
    shared_written: int = 0
    private_written: dict = field(default_factory=dict)
    checks: dict = field(default_factory=dict)
    failures: list = field(default_factory=list)


class Medha:
    def __init__(self, model: Cortex, cfg: BrainConfig | None = None, background=(), suite: TestSuite | None = None,
                 seed: int = 0):
        self.model = model
        self.cfg = cfg or BrainConfig()
        self.store = EpisodicStore()
        self.retriever = NgramRetriever()
        self.reader = Decoder(model)
        self.redactor = Redactor()
        self.suite = suite or TestSuite()
        self.versions = VersionStore(self.cfg.keep_versions)
        self.overlays: dict[str, SlotOverlay] = {}
        self.background = list(background)
        self.background_probe = self.background[:150]
        self.rng = random.Random(seed)
        self.t = 0
        self.original = model.frozen_copy()  # frozen base: teacher and drift anchor for every sleep
        self.shared_writer = Writer.build(self.cfg.shared_write, model, background=self.background,
                                          original=self.original)

    # ================================================================= wake
    def remember(self, item: Item, owner: str = "world", shareable: bool = True, source: str = "user") -> Episode:
        meta = {}
        if shareable and source != "self":
            context, found = self.redactor.redact(item.context)
            if found:
                item, meta = Item(context, item.queries), {"redacted": found}
        ep = self.store.add(Episode(item, owner, shareable, source, t=self.t, meta=meta))
        self.t += 1
        return ep

    def recall(self, prompt: str, owner: str = "world") -> Answer:
        extras = [self.overlays.get(owner)]
        text, conf = self.reader.answer(prompt, extras)
        answer = Answer(text, conf, "weights")
        ep, score = self.retriever.best(prompt, self.store.visible_to(owner))
        if ep is not None and score >= self.cfg.retrieval_threshold:
            m_text, m_conf = self.reader.answer(in_context(ep.context, prompt), extras)
            if m_conf >= conf:
                answer = Answer(m_text, m_conf, "memory", ep.uid)
        if answer.confidence < self.cfg.abstain_below:
            return Answer("I don't know", answer.confidence, "abstain")
        return answer

    # ================================================================= sleep
    def sleep(self) -> SleepReport:
        snap = self.versions.snapshot(self.model, self.overlays, note=f"before sleep at t={self.t}")
        overlays_before = set(self.overlays)
        before = self._measure()

        shared_new = self.store.episodes(shareable=True, consolidated=False, trusted=True)
        shared_old = [e.item for e in self.store.episodes(shareable=True, consolidated=True)]
        for ep in shared_new:
            self.shared_writer.write(self.model, [ep.item], replay_pool=shared_old, rng=self.rng)
            shared_old.append(ep.item)

        private_written = {}
        for owner in self.store.owners():
            new = self.store.episodes(owners=[owner], shareable=False, consolidated=False, trusted=True)
            if not new:
                continue
            overlay = self.overlays.setdefault(owner, SlotOverlay(self.model))
            writer = Writer.build(self.cfg.private_write, self.model, background=self.background, overlay=overlay,
                                  original=self.original)
            old = [e.item for e in self.store.episodes(owners=[owner], shareable=False, consolidated=True)]
            for ep in new:
                writer.write(self.model, [ep.item], replay_pool=old, rng=self.rng)
                old.append(ep.item)
            private_written[owner] = len(new)

        after = self._measure()
        failures = self._gate(before, after)
        suite = self.suite.run(self)
        failures += [f"suite:{name}" for name in suite.failures()]
        report = SleepReport(not failures, self.versions.version, len(shared_new), private_written,
                             {"before": before, "after": after}, failures)
        if failures:
            self.versions.restore(snap, self.model, self.overlays)
            for owner in set(self.overlays) - overlays_before:
                del self.overlays[owner]
            return report
        for ep in shared_new + [e for o in private_written for e in
                                self.store.episodes(owners=[o], shareable=False, consolidated=False, trusted=True)]:
            ep.consolidated = True
        report.version = self.versions.commit()
        return report

    def _measure(self) -> dict:
        shared = [q for e in self.store.episodes(shareable=True, consolidated=True) for q in e.item.queries]
        out = {"background": self.reader.evaluate(self.background_probe) if self.background_probe else float("nan"),
               "shared_old": self.reader.evaluate(shared) if shared else float("nan")}
        for owner, overlay in self.overlays.items():
            private = [q for e in self.store.episodes(owners=[owner], shareable=False, consolidated=True) for q in e.item.queries]
            if private:
                out[f"private_old:{owner}"] = self.reader.evaluate(private, [overlay])
        return out

    def _gate(self, before: dict, after: dict) -> list[str]:
        failures = []
        for key, value in before.items():
            if value != value or key not in after:  # nan: nothing to protect yet
                continue
            limit = self.cfg.gate_max_background_drop if key == "background" else self.cfg.gate_max_drop
            if before[key] - after[key] > limit:
                failures.append(f"{key} dropped {before[key]:.2f} -> {after[key]:.2f}")
        return failures

    # ================================================================= privacy
    def forget(self, owner: str) -> dict:
        episodes = self.store.forget(owner)
        overlay = self.overlays.pop(owner, None)
        return {"owner": owner, "episodes_deleted": episodes, "overlay_deleted": overlay is not None}

    # ================================================================= persistence
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "model": self.model.state_dict(), "config": self.model.cfg.to_dict(),
            "overlays": {o: ov.state_dict() for o, ov in self.overlays.items()},
            "episodes": [(e.item.context, e.item.queries, e.owner, e.shareable, e.source, e.t, e.consolidated)
                         for e in self.store.episodes()],
            "version": self.versions.version, "t": self.t,
        }, path)

    @classmethod
    def load(cls, path: str | Path, cfg: BrainConfig | None = None, background=(), device: str = "cpu") -> "Medha":
        from .config import CortexConfig

        ck = torch.load(path, map_location=device)
        model = Cortex(CortexConfig(**ck["config"])).to(device)
        model.load_state_dict(ck["model"])
        model.eval()
        brain = cls(model, cfg, background)
        for owner, state in ck["overlays"].items():
            brain.overlays[owner] = SlotOverlay(model)
            brain.overlays[owner].load_state_dict(state)
        for ctx, queries, owner, shareable, source, t, consolidated in ck["episodes"]:
            ep = brain.store.add(Episode(Item(ctx, [tuple(q) for q in queries]), owner, shareable, source, t))
            ep.consolidated = consolidated
        brain.versions.version, brain.t = ck["version"], ck["t"]
        return brain
