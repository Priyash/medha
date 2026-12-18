"""What the proposer model reads, and how its answer becomes a program.

The prompt follows AlphaEvolve's layout (research/digests/alphaevolve.md, L258-274): the problem and the records, scored
earlier programs as inspirations, the parent to improve with its score and evaluation feedback, the run's notes (the
scratchpad: ShinkaEvolve's meta-recommendations), then the instruction.

Two answer forms:
- a whole program in one ```python block (a "full" rewrite);
- one or more SEARCH/REPLACE edits of the parent (a "diff", AlphaEvolve's format). An edit applies only if its SEARCH
  text occurs in the parent exactly. A diff that does not apply is a recorded failure ("diff did not apply"), and the
  diff-apply rate is a metric. A diff prompt still accepts a full program, the fallback small models need.

Proposal-quality options (each off by default; with all of them off, build() and extract() behave exactly as before):
- feedback: the evaluator's feedback on the parent (evaluate.feedback: problem diagnostics, runtime, failure), shown
  under the parent's code (AlphaEvolve's "evaluation feedback", ShinkaEvolve's text feedback);
- meta: the run's lineage notes (evaluate.lineage_notes: which edit kinds and ideas beat their parent);
- tried: what recent children of the parent (and of the run) already tried (their IDEA: lines, idea_line()) and how each
  fared (valid / beat the parent / an unchanged copy / a repeat / failed), with the warning that copies are rejected;
- max_prompt_tokens: a prompt budget. Over it, the inspirations are cut first (shown compactly: docstrings and comments
  dropped, or as a diff against the parent when that is shorter), then dropped; then the parent's module docstring goes
  (SEARCH text is still copied from lines that exist in the parent verbatim), then the run notes, then the feedback;
- repair(): tolerant application of SEARCH/REPLACE edits for small models whose blocks drift in whitespace,
  indentation or a few characters of context (exact, then whitespace-normalised, then a unique fuzzy match), never
  applying an ambiguous match; which path each edit took is returned so the loop can count it.

A problem with a fixed frame around an editable block (problems/no_five_sphere_policy.py) may define
program_view(code) (the part prompts show: parent and inspirations) and answer_instruction(budget_s, diff) (the closing
instruction); extract() and repair() then take the view as the parent and `entry`, the function an edited block must
define. Problems without these hooks get exactly the prompts and extraction they had.
"""

from __future__ import annotations

import ast
import dataclasses
import difflib
import math
import re
from collections.abc import Sequence

from .problem import SEARCH_ENTRY, Problem
from .state import Program

FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)
EDIT = re.compile(r"<{7} SEARCH\n(.*?)\n={7}\n(.*?)\n>{7} REPLACE", re.S)
# what small models actually emit: 5-9 markers, stray spaces, CRLF, an empty REPLACE (a deletion), blocks inside fences
LOOSE_EDIT = re.compile(r"^[ \t]*<{5,9}[ \t]*SEARCH[^\n]*\n(.*?)^[ \t]*={5,9}[ \t]*\n(.*?)^[ \t]*>{5,9}[ \t]*REPLACE",
                        re.S | re.M)
FUZZY_THRESHOLD = 0.85          # repair(): a fuzzy SEARCH match must be at least this similar (difflib ratio)
CHARS_PER_TOKEN = 3.0           # estimate_tokens(): Qwen3's tokenizer gives 3.0 (problem text) to 3.4 (code) on these prompts
MATCH_PATHS = ("exact", "whitespace", "fuzzy")      # repair()'s paths, from the strictest
MAX_SHOWN_CHARS = 2500          # per inspiration: they are cut, not dropped; the parent is always shown whole
MAX_PARENT_CHARS = 14000        # a parent longer than this is refused by the prompt (it would not fit the context)

SUBSTANTIVE = ("Make ONE substantive change to the method, and name it first: start your answer with a line "
               "`IDEA: <one sentence>`. Good changes: a new move or neighbourhood, a different acceptance rule or schedule, a "
               "restart or perturbation strategy, a smarter choice of what to change next, or using information the program "
               "currently throws away. Changing only numbers, names, comments or formatting is not accepted: such answers "
               "are detected as near-copies and discarded without being run.")

TRIED_HEADER = ("Already tried from the program to improve (and lately in this run), with what came of it; do not repeat "
                "these. An unchanged copy of the program, or a near-copy, is rejected without being run:")
IDEA_LINE = re.compile(r"^[ \t>*#`-]*IDEA:[ \t]*(.+?)[ \t`*]*$", re.M)
MAX_IDEA_CHARS = 160


def idea_line(answer: str) -> str:
    """The answer's first `IDEA: ...` line (the SUBSTANTIVE instruction asks for one), cut to MAX_IDEA_CHARS; '' if none."""
    m = IDEA_LINE.search(answer or "")
    if not m:
        return ""
    idea = " ".join(m.group(1).split())
    return idea if len(idea) <= MAX_IDEA_CHARS else idea[:MAX_IDEA_CHARS - 3] + "..."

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


def estimate_tokens(text: str) -> int:
    """A conservative token count without a tokenizer (see CHARS_PER_TOKEN)."""
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def compact(code: str) -> str:
    """The code without docstrings and comments (parsed and unparsed); the code itself if it does not parse."""
    from .novelty import _strip_docstrings

    try:
        return ast.unparse(_strip_docstrings(ast.parse(code)))
    except (SyntaxError, ValueError, RecursionError):
        return code


def strip_module_docstring(code: str) -> str:
    """The code without its leading module docstring, every other line verbatim (so SEARCH text copied from what is
    left still occurs in the original exactly)."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return code
    first = tree.body[0] if tree.body else None
    if isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant) \
            and isinstance(first.value.value, str):
        lines = code.splitlines(keepends=True)
        return "".join(lines[first.end_lineno:]).lstrip("\n")
    return code


def _shown_compact(p: Program, parent_code: str, cap: int) -> str:
    """An inspiration in at most `cap` characters: its compact code, or its diff against the parent if shorter."""
    body = compact(p.code).strip()
    delta = "\n".join(difflib.unified_diff(compact(parent_code).splitlines(), body.splitlines(), "program to improve",
                                           "this program", n=1, lineterm=""))
    if delta and len(delta) < len(body):
        text, lang = f"# score {p.value:.6g}; its differences from the program to improve:\n{delta}", "diff"
    else:
        text, lang = f"# score {p.value:.6g}\n{body}", "python"
    if len(text) > cap:
        text = text[:cap] + "\n# ... (cut)"
    return f"```{lang}\n{text}\n```"


def build(problem: Problem, parent: Program, inspirations: list[Program], *, best_value: float,
          scratchpad: list[str] = (), hints: bool = False, budget_s: float = 10.0, diff: bool = False,
          feedback: str = "", meta: Sequence[str] = (), max_prompt_tokens: int = 0, substantive: bool = False,
          objective: str = "", tried: Sequence[str] = ()) -> str:
    """The prompt. feedback / meta / max_prompt_tokens are the proposal-quality options (module docstring); objective is
    graded mode's statement of how programs are judged (grading.objective); tried lists what recent children of this
    parent (and of the run) already tried and how each fared (the loop's tried_lines). Left at their defaults, the prompt
    is exactly the original one."""
    view = getattr(problem, "program_view", None)
    if view is not None:                              # a framed problem: show only the editable block
        parent = dataclasses.replace(parent, code=view(parent.code))
        inspirations = [dataclasses.replace(p, code=view(p.code)) for p in inspirations]
    if not max_prompt_tokens:
        shown = [f"```python\n{_shown(p)}\n```" for p in inspirations]
        return _assemble(problem, parent, shown, parent.code, best_value=best_value, scratchpad=list(scratchpad),
                         hints=hints, budget_s=budget_s, diff=diff, feedback=feedback, meta=list(meta),
                         substantive=substantive, objective=objective, tried=list(tried))
    # the budgeted prompt: give things up in a fixed order until it fits
    insp, notes, code, fb = list(inspirations), list(scratchpad), parent.code, feedback
    caps = [MAX_SHOWN_CHARS, 1500, 800, 400]
    meta_l, tried_l = list(meta), list(tried)

    def make(cap):
        shown = [_shown_compact(p, parent.code, cap) for p in insp]
        return _assemble(problem, parent, shown, code, best_value=best_value, scratchpad=notes, hints=hints,
                         budget_s=budget_s, diff=diff, feedback=fb, meta=meta_l, substantive=substantive,
                         objective=objective, tried=tried_l)

    def fits(text):
        return estimate_tokens(text) <= max_prompt_tokens

    for cap in caps:                                  # 1. shorter inspirations
        text = make(cap)
        if fits(text):
            return text
    while insp:                                       # 2. fewer inspirations (the last shown is the weakest)
        insp.pop()
        text = make(caps[-1])
        if fits(text):
            return text
    code = strip_module_docstring(code)               # 3. the parent without its module docstring
    text = make(caps[-1])
    while not fits(text) and (notes or meta_l or len(tried_l) > 2):   # 4. the oldest run notes, the lineage notes,
        if notes:                                                       # then all but two tried ideas
            notes.pop(0)
        elif meta_l:
            meta_l.pop()
        else:
            tried_l.pop()
        text = make(caps[-1])
    if not fits(text) and len(fb) > 300:              # 5. a shorter feedback (the parent is never cut)
        fb = fb[:300] + " ..."
        text = make(caps[-1])
    return text


def _assemble(problem: Problem, parent: Program, shown: list[str], parent_code: str, *, best_value: float,
              scratchpad: list[str], hints: bool, budget_s: float, diff: bool, feedback: str, meta: list[str],
              substantive: bool = False, objective: str = "", tried: Sequence[str] = ()) -> str:
    parts = [problem.prompt_block(hints=hints)]
    if shown:
        parts.append("Earlier programs and their scores:\n\n" + "\n\n".join(shown))
    said = f"; its last evaluation said: {parent.reason}" if parent.reason and not feedback else ""
    parts.append(f"The program to improve (score {parent.value:.6g}{said}). The best score so far is "
                 f"{best_value:.6g}.\n\n```python\n{parent_code.strip()}\n```")
    if objective:                                     # graded mode: what improvement means (grading.objective)
        parts.append(objective.strip())
    if feedback:
        parts.append("What the evaluator saw when it ran this program:\n" + feedback.strip())
    if scratchpad:
        parts.append("Notes from this run so far:\n" + "\n".join(f"- {n}" for n in scratchpad))
    if meta:
        parts.append("What has worked in this run so far (from the lineage of every program):\n"
                     + "\n".join(f"- {n}" for n in meta))
    if tried:                                         # proposal quality: 21 of 48 pilot children were copies (18 Dec)
        parts.append(TRIED_HEADER + "\n" + "\n".join(f"- {t}" for t in tried))
    if substantive:                                   # proposal quality: small models make timid edits (18 Dec MLX trial)
        parts.append(SUBSTANTIVE)
    instruction = getattr(problem, "answer_instruction", None)
    if instruction is not None:
        parts.append(instruction(budget_s, diff))
        return "\n\n".join(parts)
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


def _indent(line: str) -> int:
    return len(line.expandtabs(4)) - len(line.expandtabs(4).lstrip())


def _norm(line: str) -> str:
    return " ".join(line.split())


def _trim(lines: list[str]) -> list[str]:
    while lines and not lines[0].strip():
        lines = lines[1:]
    while lines and not lines[-1].strip():
        lines = lines[:-1]
    return lines


def _locate_whitespace(code_lines: list[str], old: list[str]) -> tuple[str, tuple[int, int] | None]:
    """('ok', span) if the SEARCH lines occur exactly once up to whitespace (blank lines ignored); 'none' / 'ambiguous'."""
    want = [_norm(x) for x in old if x.strip()]
    nonblank = [(i, _norm(x)) for i, x in enumerate(code_lines) if x.strip()]
    k = len(want)
    hits = [(nonblank[j][0], nonblank[j + k - 1][0] + 1) for j in range(len(nonblank) - k + 1)
            if [t for _, t in nonblank[j:j + k]] == want]
    if not hits:
        return "none", None
    return ("ok", hits[0]) if len(hits) == 1 else ("ambiguous", None)


def _locate_fuzzy(code_lines: list[str], old: list[str], threshold: float) -> tuple[str, tuple[int, int] | None, float]:
    """The unique window of len(old) +- 1 lines most similar to the SEARCH lines, if at least `threshold` similar.
    Ambiguous when another window that does not overlap it is also above the threshold, or an overlapping one ties."""
    target = "\n".join(_norm(x) for x in old)
    sm = difflib.SequenceMatcher(None, autojunk=False)
    sm.set_seq2(target)
    L, cands = len(old), []
    for size in (L, L - 1, L + 1):
        if size < 1:
            continue
        for s0 in range(0, len(code_lines) - size + 1):
            sm.set_seq1("\n".join(_norm(x) for x in code_lines[s0:s0 + size]))
            if sm.real_quick_ratio() < threshold or sm.quick_ratio() < threshold:
                continue
            r = sm.ratio()
            if r >= threshold:
                cands.append((r, -abs(size - L), (s0, s0 + size)))
    if not cands:
        return "none", None, 0.0
    cands.sort(reverse=True)
    best_r, best_d, (b0, b1) = cands[0]
    for r, d, (c0, c1) in cands[1:]:
        overlap = c0 < b1 and b0 < c1
        if not overlap or (r == best_r and d == best_d):
            return "ambiguous", None, best_r
    return "ok", (b0, b1), best_r


def _reindent(new: list[str], delta: int) -> list[str]:
    out = []
    for line in new:
        if not line.strip():
            out.append("")
            continue
        out.append(" " * max(0, _indent(line) + delta) + line.expandtabs(4).lstrip())
    return out


def apply_edits_tolerant(code: str, edits: list[tuple[str, str]], threshold: float = FUZZY_THRESHOLD
                         ) -> tuple[str | None, list[str], str]:
    """(edited code, the path each edit took, reason). Per edit: the exact text (as apply_edits); else the same lines up
    to whitespace and blank lines; else, for a SEARCH of 2+ non-blank lines, the unique window at least `threshold`
    similar. A whitespace or fuzzy match replaces whole lines and re-indents the REPLACE lines by the indentation drift
    of the first line. An edit that matches nowhere, or ambiguously, fails the whole answer (code None)."""
    paths: list[str] = []
    for n, (old, new) in enumerate(edits, 1):
        if not old.strip():
            return None, paths, f"diff did not apply: edit {n} has an empty SEARCH"
        if old in code:
            code = code.replace(old, new, 1)
            paths.append("exact")
            continue
        lines = code.split("\n")
        o = _trim(old.split("\n"))
        state, span = _locate_whitespace(lines, o)
        path = "whitespace"
        if state == "none" and sum(1 for x in o if x.strip()) >= 2:
            state, span, _ = _locate_fuzzy(lines, o, threshold)
            path = "fuzzy"
        if state != "ok":
            what = "matches more than one place" if state == "ambiguous" else "matches nowhere"
            return None, paths, f"diff did not apply: edit {n} {what}"
        s0, s1 = span
        first_code = next(x for x in lines[s0:s1] if x.strip())
        first_old = next(x for x in o if x.strip())
        repl = _reindent(new.split("\n") if new else [], _indent(first_code) - _indent(first_old))
        code = "\n".join(lines[:s0] + repl + lines[s1:])
        paths.append(path)
    return code, paths, ""


def parse_edits(text: str, loose: bool = False) -> list[tuple[str, str]]:
    """The SEARCH/REPLACE pairs of an answer: the strict format, or (loose) the drifted forms LOOSE_EDIT accepts."""
    if not loose:
        return EDIT.findall(text)
    text = text.replace("\r\n", "\n")
    return [(a[:-1] if a.endswith("\n") else a, b[:-1] if b.endswith("\n") else b) for a, b in LOOSE_EDIT.findall(text)]


def repair(text: str, parent_code: str, threshold: float = FUZZY_THRESHOLD, entry: str = SEARCH_ENTRY
           ) -> tuple[str | None, str, str, list[str]]:
    """extract() for an answer it could not use, made tolerant: (program, patch, reason, path of each edit).
    Loosely formatted edits are applied with apply_edits_tolerant; when they still do not apply, a complete program in
    the same answer (some models send both) is used instead."""
    edits = parse_edits(text, loose=True) if parent_code else []
    why = "no program in the answer"
    paths: list[str] = []
    if edits:
        code, paths, why = apply_edits_tolerant(parent_code, edits, threshold)
        if code is not None:
            if f"def {entry}(" not in code:
                return None, "diff", f"the edited program has no {entry}()", paths
            return code, "diff", "", paths
    blocks = [b for b in FENCE.findall(text) if f"def {entry}(" in b and "<<<<<<<" not in b
              and ">>>>>>>" not in b]
    if blocks:
        return blocks[-1].strip() + "\n", "full", "", paths
    return None, "diff" if edits else "full", why, paths


def extract(text: str, parent_code: str = "", entry: str = SEARCH_ENTRY) -> tuple[str | None, str, str]:
    """(program, patch, reason). patch is "diff" or "full"; reason is "" when a program was obtained.
    SEARCH/REPLACE edits of the parent are used first; otherwise the last fenced block that defines the entry function."""
    edits = EDIT.findall(text)
    if edits and parent_code:
        code = apply_edits(parent_code, edits)
        if code is None:
            return None, "diff", "diff did not apply"
        if f"def {entry}(" not in code:
            return None, "diff", f"the edited program has no {entry}()"
        return code, "diff", ""
    blocks = [b for b in FENCE.findall(text) if f"def {entry}(" in b]
    if blocks:
        return blocks[-1].strip() + "\n", "full", ""
    return None, "full", "no program in the answer"


__all__ = ["build", "extract", "apply_edits", "apply_edits_tolerant", "parse_edits", "repair", "estimate_tokens",
           "compact", "strip_module_docstring", "idea_line", "MATCH_PATHS", "FUZZY_THRESHOLD", "TRIED_HEADER"]
