"""Strip obvious personal identifiers before anything is marked shareable."""

from __future__ import annotations

import re


class Redactor:
    PATTERNS = {
        "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
        "card": re.compile(r"\b(?:\d[ -]?){13,19}\b"),
        "phone": re.compile(r"\+?\d[\d -]{8,}\d"),
        "aadhaar": re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b"),
    }

    def __init__(self, placeholder: str = "[redacted]"):
        self.placeholder = placeholder

    def redact(self, text: str) -> tuple[str, list[str]]:
        found = []
        for name, pat in self.PATTERNS.items():
            if pat.search(text):
                found.append(name)
                text = pat.sub(self.placeholder, text)
        return text, found
