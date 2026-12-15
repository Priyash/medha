"""Non-redundancy, checked by behaviour (not by syntax): a helper that computes the same function as an
existing primitive, step chunk or library entry is an alias and is rejected.

The probe inputs are fixed by the orchestrator (seeded, including edge cases: empty, singleton, long,
repeated, descending lists); the model never sees or chooses them.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import random

from .dsl import PRIMITIVES, Step, run_steps


def probe_inputs(seed: int = 7, n: int = 24) -> list[list[int]]:
    rng = random.Random(seed)
    edge = [[], [5], [3, 3, 3], list(range(12, 0, -1)), [0, 9, 0, 9, 1], list(range(20))]
    return edge + [[rng.randint(0, 9) for _ in range(rng.randint(1, 9))] for _ in range(n)]


def _key(outputs) -> str:
    return hashlib.sha256(json.dumps(outputs, default=str).encode()).hexdigest()


class BehaviouralFingerprint:
    def __init__(self, executor, inputs=None, max_chunk: int = 2):
        self.executor, self.inputs = executor, inputs or probe_inputs()
        self.table: dict[str, tuple] = {}   # fingerprint -> step chunk computing that function
        steps = [Step(op, k) for op, (ks, _) in sorted(PRIMITIVES.items()) for k in ks]
        for n in range(1, max_chunk + 1):
            for chunk in itertools.product(steps, repeat=n):
                outs = []
                for xs in self.inputs:
                    try:
                        outs.append(run_steps(chunk, list(xs)))
                    except Exception as e:  # noqa: BLE001 - errors are part of the behaviour
                        outs.append({"error": type(e).__name__})
                self.table.setdefault(_key(outs), chunk)

    def of(self, name: str, src: str) -> str | None:
        outs = self.executor.run(f"{src}\ndef solve(xs):\n    return {name}(xs)\n", self.inputs)
        return None if outs is None else _key(outs)

    def chunk_of(self, name: str, src: str) -> tuple | None:
        """The shortest step chunk this helper computes, if any (lets the MDL gate price it)."""
        fp = self.of(name, src)
        return self.table.get(fp) if fp else None

    def alias(self, name: str, src: str, library_entries: dict) -> str:
        """'' if new; otherwise what it duplicates."""
        fp = self.of(name, src)
        if fp is None:
            return "crashes on probe inputs"
        chunk = self.table.get(fp)
        if chunk is not None and len(chunk) == 1:
            return f"alias of primitive {chunk[0]}"
        for other, entry in library_entries.items():
            if self.of(other, entry.code) == fp:
                return f"alias of library entry {other}"
        return ""
