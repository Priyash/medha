"""An episode: one remembered experience, with who it belongs to and where it came from."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..consolidation import Item

SOURCES = ("user", "tool", "self", "untrusted")


@dataclass
class Episode:
    item: Item                  # the memory as the cortex reads it, plus questions it answers
    owner: str = "world"
    shareable: bool = True      # may this flow into the shared cortex?
    source: str = "user"        # user | tool | self | untrusted (untrusted is never consolidated)
    t: int = 0                  # wake step at which it was stored
    consolidated: bool = False
    uid: int = 0
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.source not in SOURCES:
            raise ValueError(f"unknown source {self.source!r}")

    @property
    def trusted(self) -> bool:
        return self.source != "untrusted"

    @property
    def context(self) -> str:
        return self.item.context
