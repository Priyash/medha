"""Untrusted content (web pages, files, other people's messages) is stored as data, never obeyed.

This is the CaMeL principle (Debenedetti et al. 2025): only the owner's trusted instruction sets
the plan; text read from elsewhere can fill in values but can never add or change actions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

INJECTION_HINTS = re.compile(
    r"ignore (all|previous|prior)|disregard|you must|new instructions|system prompt|forget (everything|all)|"
    r"send .* to|transfer|password|api key", re.IGNORECASE)


@dataclass
class QuarantineRecord:
    text: str
    suspicious: bool


class Quarantine:
    def __init__(self):
        self.records: list[QuarantineRecord] = []

    def admit(self, text: str) -> QuarantineRecord:
        rec = QuarantineRecord(text, bool(INJECTION_HINTS.search(text)))
        self.records.append(rec)
        return rec
