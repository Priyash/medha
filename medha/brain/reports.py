"""What the brain returns: an answer with its provenance, and the report of one sleep."""

from __future__ import annotations

from dataclasses import dataclass, field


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
