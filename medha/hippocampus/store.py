"""The episodic store, sharded by owner.

Each owner's episodes live in their own shard, so forgetting a person is one deletion (the SISA
idea of Bourtoule et al. 2021, applied to memory). Every episode keeps its provenance.
"""

from __future__ import annotations

from typing import Iterable

from .episode import Episode


class EpisodicStore:
    def __init__(self):
        self._shards: dict[str, list[Episode]] = {}
        self._uid = 0

    def add(self, ep: Episode) -> Episode:
        self._uid += 1
        ep.uid = self._uid
        self._shards.setdefault(ep.owner, []).append(ep)
        return ep

    def episodes(self, owners: Iterable[str] | None = None, shareable: bool | None = None,
                 consolidated: bool | None = None, trusted: bool | None = None) -> list[Episode]:
        owners = None if owners is None else set(owners)
        out = []
        for owner, shard in self._shards.items():
            if owners is not None and owner not in owners:
                continue
            for ep in shard:
                if shareable is not None and ep.shareable != shareable:
                    continue
                if consolidated is not None and ep.consolidated != consolidated:
                    continue
                if trusted is not None and ep.trusted != trusted:
                    continue
                out.append(ep)
        return out

    def visible_to(self, owner: str) -> list[Episode]:
        """What `owner` may recall: shareable episodes plus their own private ones."""
        return [ep for shard in self._shards.values() for ep in shard if ep.shareable or ep.owner == owner]

    def forget(self, owner: str) -> int:
        return len(self._shards.pop(owner, []))

    def owners(self) -> list[str]:
        return sorted(self._shards)

    def __len__(self) -> int:
        return sum(len(s) for s in self._shards.values())
