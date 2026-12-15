"""What the proposer model reads, and how its answer becomes a program.

The prompt follows AlphaEvolve's layout (research/digests/alphaevolve.md, L258-274): the problem and the records, scored
earlier programs as inspirations, the parent to improve with its score and evaluation feedback, the run's notes (the
scratchpad: ShinkaEvolve's meta-recommendations), then the instruction. The answer is a whole program in one ```python
block. Diff-style answers come later (step 3), with this full rewrite kept as the fallback that small models need.
"""

from __future__ import annotations

import re

from .problem import SEARCH_ENTRY, Problem
from .state import Program

FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)
MAX_SHOWN_CHARS = 6000          # per program in a prompt: long programs are cut, not dropped


def _shown(p: Program) -> str:
    code = p.code if len(p.code) <= MAX_SHOWN_CHARS else p.code[:MAX_SHOWN_CHARS] + "\n# ... (cut)"
    return f"# score {p.value:.6g}\n{code.strip()}"


def build(problem: Problem, parent: Program, inspirations: list[Program], *, best_value: float,
          scratchpad: list[str] = (), hints: bool = False, budget_s: float = 10.0) -> str:
    parts = [problem.prompt_block(hints=hints)]
    if inspirations:
        parts.append("Earlier programs and their scores:\n\n" + "\n\n".join(
            f"```python\n{_shown(p)}\n```" for p in inspirations))
    feedback = f"; its last evaluation said: {parent.reason}" if parent.reason else ""
    parts.append(f"The program to improve (score {parent.value:.6g}{feedback}). The best score so far is "
                 f"{best_value:.6g}.\n\n```python\n{parent.code.strip()}\n```")
    if scratchpad:
        parts.append("Notes from this run so far:\n" + "\n".join(f"- {n}" for n in scratchpad))
    parts.append(f"Write an improved version. `{SEARCH_ENTRY}(best, budget_s, seed)` receives the best construction "
                 f"so far and about {budget_s:g} seconds; it must return a construction no worse than it can manage. "
                 "Reply with the complete program in one ```python block.")
    return "\n\n".join(parts)


def extract(text: str) -> str | None:
    """The last fenced Python block that defines the entry function (models often draft, then correct), else None."""
    blocks = [b for b in FENCE.findall(text) if f"def {SEARCH_ENTRY}(" in b]
    return blocks[-1].strip() + "\n" if blocks else None


__all__ = ["build", "extract"]
