"""The librarian's cross-run memory: which programs worked on a problem, kept as small JSON "skills" in a directory.

    <dir>/<problem key>/<name>.json     one skill: the program, the value it reached, how much it beat its parent, a note

A later run on the same problem is offered the best few: their programs join the seed programs (every island starts with
them), and their notes go into the scratchpad the evolvers' prompts show. A run saves its best improving programs at the
end; a directory keeps at most `keep` skills a problem (the best by value), so it stays small enough to read by hand.

Plain files, no database: a skill is auditable, and deleting one is deleting a file.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from ..discovery.problem import Problem
from ..discovery.state import RunState


@dataclass
class Skill:
    name: str                    # the first 12 hex digits of the program's hash (whitespace-normalised)
    problem: str
    program: str
    value: float                 # the problem's score the program reached
    gain: float                  # fitness over its parent's (higher is better for every problem)
    note: str
    source: str = ""             # the run that found it
    created: float = 0.0


def skill_name(code: str) -> str:
    return hashlib.sha256(" ".join(code.split()).encode()).hexdigest()[:12]


class Library:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def _dir(self, problem: str) -> Path:
        return self.root / problem

    def load(self, problem: str) -> list[Skill]:
        d = self._dir(problem)
        if not d.is_dir():
            return []
        return [Skill(**json.loads(f.read_text())) for f in sorted(d.glob("*.json"))]

    def offer(self, problem: Problem, k: int) -> list[Skill]:
        """The best k skills for this problem, best first."""
        return sorted(self.load(problem.key), key=lambda s: -_fitness(problem, s.value))[:max(0, k)]

    def save(self, problem: Problem, st: RunState, source: str = "", top: int = 2, keep: int = 8) -> list[Skill]:
        """Write the run's `top` best programs that beat their parent; prune the problem's skills to the best `keep`."""
        have = {s.name for s in self.load(problem.key)}
        improved = [p for p in st.programs if p.valid and p.parent is not None and p.patch in ("full", "diff")
                    and st.by_id(p.parent).valid and p.fitness > st.by_id(p.parent).fitness]   # a debug fix has no gain
        out = []
        for p in sorted(improved, key=lambda p: -p.fitness):
            name = skill_name(p.code)
            if name in have:
                continue
            gain = p.fitness - st.by_id(p.parent).fitness
            s = Skill(name, problem.key, p.code, p.value, gain,
                      f"a {p.patch} rewrite by {p.model or 'a model'} beat its parent by {gain:.3g} and reached "
                      f"{p.value:.6g} (generation {p.generation})", source, time.time())
            self._dir(problem.key).mkdir(parents=True, exist_ok=True)
            (self._dir(problem.key) / f"{name}.json").write_text(json.dumps(asdict(s), indent=1, allow_nan=True))
            have.add(name)
            out.append(s)
            if len(out) >= top:
                break
        for s in sorted(self.load(problem.key), key=lambda s: -_fitness(problem, s.value))[keep:]:
            (self._dir(problem.key) / f"{s.name}.json").unlink(missing_ok=True)
            out = [o for o in out if o.name != s.name]
        return out


def _fitness(problem: Problem, value: float) -> float:
    return float("-inf") if value != value else (-value if problem.direction == "min" else value)


__all__ = ["Skill", "Library", "skill_name"]
