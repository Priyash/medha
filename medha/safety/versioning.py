"""Versioned snapshots of the cortex and overlays, so any consolidation can be undone."""

from __future__ import annotations

import copy
from dataclasses import dataclass


@dataclass
class Snapshot:
    version: int
    model_state: dict
    overlay_states: dict
    note: str = ""


class VersionStore:
    def __init__(self, keep: int = 5):
        self.keep = keep
        self.snapshots: list[Snapshot] = []
        self.version = 0

    def snapshot(self, model, overlays: dict, note: str = "") -> Snapshot:
        snap = Snapshot(self.version, copy.deepcopy(model.mutable_state()),
                        {o: copy.deepcopy(ov.state_dict()) for o, ov in overlays.items()}, note)
        self.snapshots.append(snap)
        self.snapshots = self.snapshots[-self.keep:]
        return snap

    def restore(self, snap: Snapshot, model, overlays: dict) -> None:
        model.load_mutable_state(snap.model_state)
        for owner, state in snap.overlay_states.items():
            if owner in overlays:  # an owner deleted since the snapshot stays deleted
                overlays[owner].load_state_dict(state)

    def commit(self) -> int:
        self.version += 1
        return self.version
