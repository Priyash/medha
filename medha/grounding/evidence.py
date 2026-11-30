"""Provenance of one source, and the verdict an oracle returns for one claim."""

from __future__ import annotations

from dataclasses import dataclass, field

TIERS = ("A", "B", "C")                                      # execution, time, corroboration
VERDICTS = ("known", "contested", "untrusted", "gap")        # the CSE triage labels, one to one


@dataclass(frozen=True)
class Source:
    """One document as the oracle sees it. Only provenance matters here, never the model's opinion of it."""

    uid: str
    text: str = ""
    publisher: str = ""             # who published it (the same publisher is one witness)
    lineage: str = ""               # crawl / feed / syndication lineage (the same lineage is one witness)
    lang: str = "en"
    translated_from: str = ""       # uid of the original, if this is a translation: a copy, never a witness
    synthetic: bool = False         # machine-generated text (e.g. a synthetic corpus split): never a witness
    trusted: bool = True            # quarantined sources are never witnesses
    t: int = 0                      # publication time (any monotone clock)

    @property
    def witness(self) -> bool:
        return self.trusted and not self.translated_from and not self.synthetic

    @classmethod
    def from_episode(cls, ep) -> "Source":
        m = ep.meta or {}
        return cls(uid=str(m.get("uid", ep.uid)), text=ep.item.context, publisher=m.get("publisher", ""),
                   lineage=m.get("lineage", ""), lang=m.get("lang", "en"),
                   translated_from=m.get("translated_from", ""), synthetic=bool(m.get("synthetic", False)),
                   trusted=ep.trusted, t=m.get("t", ep.t))


@dataclass
class Evidence:
    verdict: str                    # known | contested | untrusted | gap
    tier: str | None = None         # A | B | C, or None when nothing qualified
    answer: str = ""
    clusters: int = 0               # independent clusters supporting the answer
    against: int = 0                # independent clusters supporting something else
    langs: tuple = ()               # languages of the supporting witnesses
    provenance: list = field(default_factory=list)   # uids of the supporting witnesses
    confidence: float = 0.0
    reason: str = ""

    def __post_init__(self):
        if self.verdict not in VERDICTS:
            raise ValueError(f"unknown verdict {self.verdict!r}")
        if self.tier is not None and self.tier not in TIERS:
            raise ValueError(f"unknown tier {self.tier!r}")

    @property
    def writable(self) -> bool:
        return self.verdict == "known" and self.tier is not None
