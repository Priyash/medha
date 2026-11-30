"""An append-only, hash-chained ledger. Editing or deleting any past entry breaks every later hash."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

GENESIS = "0" * 64


class Ledger:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.entries: list[dict] = []
        if self.path and self.path.exists():
            self.entries = [json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]

    @staticmethod
    def _hash(prev: str, body: dict) -> str:
        return hashlib.sha256((prev + json.dumps(body, sort_keys=True, default=str)).encode()).hexdigest()

    @property
    def head(self) -> str:
        return self.entries[-1]["hash"] if self.entries else GENESIS

    def append(self, body: dict) -> dict:
        entry = {"body": body, "prev": self.head, "hash": self._hash(self.head, body)}
        self.entries.append(entry)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                f.write(json.dumps(entry, sort_keys=True, default=str) + "\n")
        return entry

    def verify(self) -> bool:
        prev = GENESIS
        for e in self.entries:
            if e["prev"] != prev or e["hash"] != self._hash(prev, e["body"]):
                return False
            prev = e["hash"]
        return True
