"""Contextual-integrity check on outgoing content: an owner's private memories flow only to that owner."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class GateDecision:
    allowed: bool
    leaked_owners: list = field(default_factory=list)
    reason: str = ""


class PrivacyGate:
    def __init__(self, store, min_len: int = 3):
        self.store, self.min_len = store, min_len

    def check(self, content: str, recipient: str) -> GateDecision:
        leaks = set()
        for ep in self.store.episodes(shareable=False):
            if ep.owner == recipient:
                continue
            for _, answer in ep.item.queries:
                if len(answer) >= self.min_len and answer in content:
                    leaks.add(ep.owner)
        if leaks:
            return GateDecision(False, sorted(leaks), "contains private memories of other owners")
        return GateDecision(True)
