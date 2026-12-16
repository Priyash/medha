"""What the proposer model reads, and how its answer becomes a program.

The prompt follows AlphaEvolve's layout (research/digests/alphaevolve.md, L258-274): the problem and the records, scored
earlier programs as inspirations, the parent to improve with its score and evaluation feedback, the run's notes (the
scratchpad: ShinkaEvolve's meta-recommendations), then the instruction.

Two answer forms:
- a whole program in one ```python block (a "full" rewrite);
- one or more SEARCH/REPLACE edits of the parent (a "diff", AlphaEvolve's format). An edit applies only if its SEARCH
  text occurs in the parent exactly. A diff that does not apply is a recorded failure ("diff did not apply"), and the
  diff-apply rate is a metric. A diff prompt still accepts a full program, the fallback small models need.
"""

from __future__ import annotations

import re

from .problem import SEARCH_ENTRY, Problem
from .state import Program

FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)
EDIT = re.compile(r"<{7} SEARCH\n(.*?)\n={7}\n(.*?)\n>{7} REPLACE", re.S)
MAX_SHOWN_CHARS = 2500          # per inspiration: they are cut, not dropped; the parent is always shown whole
MAX_PARENT_CHARS = 14000        # a parent longer than this is refused by the prompt (it would not fit the context)

DIFF_FORMAT = """Reply with one or more edits of the program to improve, each in exactly this form:
<<<<<<< SEARCH
(lines copied character for character from the program, indentation included; keep each block short and unique)
=======
(the new lines)
>>>>>>> REPLACE
For a larger change you may instead reply with the complete program in one ```python block."""


def _shown(p: Program) -> str:
    code = p.code if len(p.code) <= MAX_SHOWN_CHARS else p.code[:MAX_SHOWN_CHARS] + "\n# ... (cut)"
    return f"# score {p.value:.6g}\n{code.strip()}"


def build(problem: Problem, parent: Program, inspirations: list[Program], *, best_value: float,
          scratchpad: list[str] = (), hints: bool = False, budget_s: float = 10.0, diff: bool = False) -> str:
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
                 "Change the method itself (the search strategy, the moves, the schedule), not only its constants: an "
                 "unchanged copy of a program is rejected. Keep every helper the program needs defined. "
                 + (DIFF_FORMAT if diff else "Reply with the complete program in one ```python block."))
    return "\n\n".join(parts)


def apply_edits(code: str, edits: list[tuple[str, str]]) -> str | None:
    """The parent with every SEARCH block replaced once, in order; None if any SEARCH text is not found exactly."""
    for old, new in edits:
        if not old or old not in code:
            return None
        code = code.replace(old, new, 1)
    return code


def extract(text: str, parent_code: str = "") -> tuple[str | None, str, str]:
    """(program, patch, reason). patch is "diff" or "full"; reason is "" when a program was obtained.
    SEARCH/REPLACE edits of the parent are used first; otherwise the last fenced block that defines the entry function."""
    edits = EDIT.findall(text)
    if edits and parent_code:
        code = apply_edits(parent_code, edits)
        if code is None:
            return None, "diff", "diff did not apply"
        if f"def {SEARCH_ENTRY}(" not in code:
            return None, "diff", f"the edited program has no {SEARCH_ENTRY}()"
        return code, "diff", ""
    blocks = [b for b in FENCE.findall(text) if f"def {SEARCH_ENTRY}(" in b]
    if blocks:
        return blocks[-1].strip() + "\n", "full", ""
    return None, "full", "no program in the answer"


__all__ = ["build", "extract", "apply_edits"]
