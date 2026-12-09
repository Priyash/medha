"""What gets consolidated: an item is a memory the model can read, plus questions it answers."""

from __future__ import annotations

from dataclasses import dataclass, field

CONTEXT_OPEN, CONTEXT_CLOSE = "c:", "|"


def in_context(context: str, prompt: str) -> str:
    """How the cortex reads a memory in its context (the format it was pretrained on)."""
    return f"{CONTEXT_OPEN}{context}{CONTEXT_CLOSE}{prompt}"


@dataclass
class Item:
    context: str
    queries: list = field(default_factory=list)  # [(prompt, answer)]
    subject: str | None = None  # what the fact is about (e.g. a country): CPS can key its gate there (cps_key)


@dataclass
class QueryRow:
    """One training row inside a write: which memory, which question, and the teacher's answer path."""

    context: str
    prompt: str
    answer: str
    teacher_tokens: list | None = None
    subject: str | None = None
