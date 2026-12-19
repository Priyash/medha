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

Small-model options (each off by default; off, build() is byte-identical to the prompt without them), from the 18 Dec
proposal study (results/proposal_study: an 8B model copies the inspiration programs it is shown, answers the same prompt
the same way, makes timid edits, and breaks whole policies when it rewrites them):
- inspiration_summaries: earlier programs shown as one-line idea summaries with their scores (describe_change: what
  changed against their own parent, plus their IDEA: line), never as code;
- direction / nonce: the search direction this child must change (the loop cycles a fixed list, the problem's
  search_directions or DIRECTIONS), and a per-child request id so otherwise-equal prompts differ;
- hook / hook_signature: the answer rewrites only that one function of the parent (HOOK_INSTRUCTION); hook_code()
  finds it in the answer and splice_function() puts it back into the parent by name (ast-based);
- helpers: the problem's helper_api (safe helpers of the engine) appended to the problem block;
- guidance: short prose descriptions of substantive edits that could help (no code).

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


# small-model directions for problems without their own search_directions: (name, hook, what to change)
DIRECTIONS = (
    ("acceptance rule", "", "which worse candidates are accepted, and how that changes over the run"),
    ("move choice", "", "which change is tried next and how candidates are scored"),
    ("restart strategy", "", "when and how the search restarts or perturbs a stalled solution"),
    ("schedule", "", "how step sizes, temperatures or sample sizes change with the time left"),
    ("construction heuristic", "", "how a solution is built from scratch or repaired"),
)
SUMMARY_HEADER = ("Other programs of this run, as ideas with their scores (their code is not shown; find a change of your "
                  "own rather than repeating one of these):")
GUIDANCE_HEADER = ("Examples of substantive changes that could plausibly help (descriptions, not code; use one only if it "
                   "fits your direction, or do something better):")
HOOK_INSTRUCTION = ("Rewrite only the function `{signature}` of the {what} above{missing}; every other line stays exactly "
                    "as it is (the other functions, the constants, the data they keep). Make a real change to how "
                    "`{name}` works, not only to its numbers. Keep its parameters. Reply with just the new definition of "
                    "`{name}` in one ```python block{idea}; you may put new helper functions or new constants (names "
                    "the {what} does not use yet) above it, and anything else is ignored. A value it computes but never "
                    "uses is refused (it would change nothing).")
MAX_SUMMARY_CHARS = 220


def describe_change(old: str, new: str) -> str:
    """One line on what `new` changed against `old`, from their top-level definitions (functions rewritten, added or
    removed; constants changed, with old -> new values; new constants)."""
    from .novelty import _strip_docstrings

    def top(code):
        try:
            tree = _strip_docstrings(ast.parse(code))
        except (SyntaxError, ValueError, RecursionError):
            return None
        fns, consts = {}, {}
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                fns[node.name] = ast.dump(node)
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        consts[t.id] = ast.unparse(node.value)
        return fns, consts

    a, b = top(old), top(new)
    if a is None or b is None:
        return "a rewrite (its code does not parse)"
    (fa, ca), (fb, cb) = a, b
    parts = []
    if rewrote := [n for n in fb if n in fa and fa[n] != fb[n]]:
        parts.append("rewrote " + ", ".join(rewrote))
    if added := [n for n in fb if n not in fa]:
        parts.append("added " + ", ".join(added))
    if removed := [n for n in fa if n not in fb]:
        parts.append("removed " + ", ".join(removed))
    changed = [f"{n} {_short(ca[n])} -> {_short(cb[n])}" for n in cb if n in ca and ca[n] != cb[n]]
    if changed:
        parts.append(", ".join(changed))
    if fresh := [n for n in cb if n not in ca]:
        parts.append("new constants " + ", ".join(fresh))
    text = "; ".join(parts) or "the same code as its parent (only comments or layout differ)"
    return text if len(text) <= MAX_SUMMARY_CHARS else text[:MAX_SUMMARY_CHARS - 3] + "..."


def _short(expr: str) -> str:
    return expr if len(expr) <= 24 else expr[:21] + "..."


def hook_code(text: str, name: str) -> str | None:
    """The code of a hook answer: the last ```python block that defines `name` at top level; else, unfenced, the lines
    from `def name(` to the end of its body. None when the answer has no definition of `name`."""
    head = re.compile(rf"^def {re.escape(name)}\s*\(", re.M)
    blocks = [b for b in FENCE.findall(text or "") if head.search(b)]
    if blocks:
        return blocks[-1]
    m = head.search(text or "")
    if not m:
        return None
    lines = text[m.start():].split("\n")
    body = [lines[0]]
    for line in lines[1:]:
        if line.strip() and not line[:1].isspace():
            break
        body.append(line)
    return "\n".join(body).rstrip() + "\n"


def _bound_names(stmt) -> list[str]:
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [stmt.name]
    if isinstance(stmt, ast.Assign):
        return [n.id for t in stmt.targets for n in ast.walk(t) if isinstance(n, ast.Name)]
    if isinstance(stmt, (ast.AnnAssign, ast.AugAssign)) and isinstance(stmt.target, ast.Name):
        return [stmt.target.id]
    if isinstance(stmt, (ast.Import, ast.ImportFrom)):
        return [(al.asname or al.name).split(".")[0] for al in stmt.names]
    return []


def _arity(args: ast.arguments) -> tuple[int, int, bool]:
    """(required positional parameters, all positional parameters, has *args)."""
    pos = len(args.posonlyargs) + len(args.args)
    return pos - len(args.defaults), pos, args.vararg is not None


def unused_locals(fn: ast.FunctionDef) -> list[str]:
    """Names a function assigns with a plain `name = ...` (or `name += ...`) and never reads, nested functions included
    (tuple unpacking and names starting with an underscore are not counted): a small model's typical dead edit computes
    a new score and then ignores it."""
    stored, loaded = [], set()
    nonlocal_ = {x for node in ast.walk(fn) if isinstance(node, (ast.Global, ast.Nonlocal)) for x in node.names}
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign):
            stored += [t.id for t in node.targets if isinstance(t, ast.Name)]
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)) and isinstance(node.target, ast.Name):
            stored.append(node.target.id)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            loaded.add(node.id)
    return sorted({x for x in stored if x not in loaded and x not in nonlocal_ and not x.startswith("_")})


def splice_function(view: str, code: str, name: str, signature: str = "") -> tuple[str | None, str, dict]:
    """Hook mode: `view` (the parent's editable code) with its top-level function `name` replaced by the one `code`
    defines (added at the end when the parent has none), every other line of the parent verbatim. Top-level functions,
    constants and imports of `code` with names the parent does not bind yet are kept (put before the function);
    redefinitions of the parent's other names are ignored (listed in the info). Returns (new view, reason, info); the
    view is None, with the reason, when `code` does not parse, defines no top-level `name`, or changes its parameters
    (it must still take the positional arguments of the parent's `name`, or of `signature` when the parent has none)."""
    try:
        parent = ast.parse(view)
    except (SyntaxError, ValueError) as e:
        return None, f"the program to edit does not parse ({e})", {}
    try:
        answer = ast.parse(code)
    except SyntaxError as e:
        return None, f"SyntaxError in the answer: {e.msg} (line {e.lineno})", {}
    except (ValueError, RecursionError) as e:
        return None, f"the answer does not parse ({e})", {}
    new = [n for n in answer.body if isinstance(n, ast.FunctionDef) and n.name == name]
    if not new:
        return None, f"the answer defines no top-level {name}()", {}
    new = new[-1]
    old = next((n for n in parent.body if isinstance(n, ast.FunctionDef) and n.name == name), None)
    want = old.args if old is not None else None
    if want is None and signature:
        try:
            want = ast.parse(f"def {signature.split('->')[0].strip()}: pass").body[0].args
        except SyntaxError:
            want = None
    if want is not None:
        need, (lo, hi, star) = _arity(want)[0], _arity(new.args)
        if lo > need or (hi < need and not star):
            return None, (f"the new {name}() must keep its parameters "
                          f"({ast.unparse(want)}), not ({ast.unparse(new.args)})"), {}
    if dead := unused_locals(new):
        return None, (f"the new {name}() computes {', '.join(dead)} but never uses it (the change would do nothing): "
                      "use what you compute, or leave it out"), {}
    taken = {x for stmt in parent.body for x in _bound_names(stmt)}
    src = code.split("\n")

    def segment(node) -> list[str]:
        first = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        return src[first - 1:node.end_lineno]

    extras, added, ignored = [], [], []
    for stmt in answer.body:
        if stmt is new:
            continue
        names = _bound_names(stmt)
        if names and not set(names) & taken and name not in names:
            extras += segment(stmt) + ([""] if isinstance(stmt, ast.FunctionDef) else [])
            added += names
            taken |= set(names)
        elif names and name not in names:
            ignored += [x for x in names if x in taken]
    block = ([*extras, ""] if extras else []) + segment(new)
    lines = view.rstrip("\n").split("\n")
    if old is not None:
        first = min([old.lineno] + [d.lineno for d in old.decorator_list])
        out = lines[:first - 1] + block + lines[old.end_lineno:]
    else:
        out = lines + ["", ""] + block
    text = "\n".join(out).rstrip("\n") + "\n"
    try:
        ast.parse(text)
    except SyntaxError as e:
        return None, f"the spliced program does not parse: {e.msg} (line {e.lineno})", {}
    return text, "", {"hook": name, **({"hook_added": added} if added else {}),
                      **({"hook_ignored": sorted(set(ignored))} if ignored else {})}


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
          objective: str = "", tried: Sequence[str] = (), inspiration_summaries: Sequence[str] | None = None,
          direction: str = "", nonce: str = "", hook: str = "", hook_signature: str = "", helpers: bool = False,
          guidance: Sequence[str] = ()) -> str:
    """The prompt. feedback / meta / max_prompt_tokens are the proposal-quality options (module docstring); objective is
    graded mode's statement of how programs are judged (grading.objective); tried lists what recent children of this
    parent (and of the run) already tried and how each fared (the loop's tried_lines). inspiration_summaries (shown
    instead of the inspirations' code), direction, nonce, hook (+ hook_signature), helpers and guidance are the
    small-model options. Left at their defaults, the prompt is exactly the original one."""
    view = getattr(problem, "program_view", None)
    if view is not None:                              # a framed problem: show only the editable block
        parent = dataclasses.replace(parent, code=view(parent.code))
        inspirations = [dataclasses.replace(p, code=view(p.code)) for p in inspirations]
    small = dict(summaries=list(inspiration_summaries or ()), direction=direction, nonce=nonce, hook=hook,
                 hook_signature=hook_signature, helpers=helpers, guidance=list(guidance))
    if inspiration_summaries is not None:             # summary mode: never any inspiration code
        inspirations = []
    if not max_prompt_tokens:
        shown = [f"```python\n{_shown(p)}\n```" for p in inspirations]
        return _assemble(problem, parent, shown, parent.code, best_value=best_value, scratchpad=list(scratchpad),
                         hints=hints, budget_s=budget_s, diff=diff, feedback=feedback, meta=list(meta),
                         substantive=substantive, objective=objective, tried=list(tried), **small)
    # the budgeted prompt: give things up in a fixed order until it fits
    insp, notes, code, fb = list(inspirations), list(scratchpad), parent.code, feedback
    caps = [MAX_SHOWN_CHARS, 1500, 800, 400]
    meta_l, tried_l = list(meta), list(tried)

    def make(cap):
        shown = [_shown_compact(p, parent.code, cap) for p in insp]
        return _assemble(problem, parent, shown, code, best_value=best_value, scratchpad=notes, hints=hints,
                         budget_s=budget_s, diff=diff, feedback=fb, meta=meta_l, substantive=substantive,
                         objective=objective, tried=tried_l, **small)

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
              substantive: bool = False, objective: str = "", tried: Sequence[str] = (), summaries: Sequence[str] = (),
              direction: str = "", nonce: str = "", hook: str = "", hook_signature: str = "", helpers: bool = False,
              guidance: Sequence[str] = ()) -> str:
    parts = [problem.prompt_block(hints=hints)]
    if helpers and getattr(problem, "helper_api", ""):
        parts[0] += "\n" + problem.helper_api.strip()
    if shown:
        parts.append("Earlier programs and their scores:\n\n" + "\n\n".join(shown))
    elif summaries:                                   # small models copy shown code (18 Dec proposal study)
        parts.append(SUMMARY_HEADER + "\n" + "\n".join(f"- {x}" for x in summaries))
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
        parts.append(getattr(problem, "tried_header", "") or TRIED_HEADER)   # a problem may word it for its own mode
        parts[-1] += "\n" + "\n".join(f"- {t}" for t in tried)
    if substantive:                                   # proposal quality: small models make timid edits (18 Dec MLX trial)
        parts.append(getattr(problem, "substantive_instruction", "") or SUBSTANTIVE)
    if guidance:
        parts.append(GUIDANCE_HEADER + "\n" + "\n".join(f"- {g}" for g in guidance))
    if direction:
        parts.append(direction.strip())
    if hook:                                          # hook mode: one function, spliced back by name
        what = (getattr(problem, "block_name", "") or "policy") if getattr(problem, "program_view", None) is not None \
            else "program"
        has = re.search(rf"^def {re.escape(hook)}\s*\(", parent_code, re.M) is not None
        parts.append(HOOK_INSTRUCTION.format(signature=hook_signature or f"{hook}(...)", name=hook, what=what,
                                             missing="" if has else " (it has none yet: write one)",
                                             idea=", after your IDEA: line" if substantive else ""))
        return _tail(parts, nonce)
    instruction = getattr(problem, "answer_instruction", None)
    if instruction is not None:
        parts.append(instruction(budget_s, diff))
        return _tail(parts, nonce)
    parts.append(f"Write an improved version. `{SEARCH_ENTRY}(best, budget_s, seed)` receives the best construction "
                 f"so far and about {budget_s:g} seconds; it must return a construction no worse than it can manage. "
                 "Change the method itself (the search strategy, the moves, the schedule), not only its constants: an "
                 "unchanged copy of a program is rejected. Keep every helper the program needs defined. "
                 + (DIFF_FORMAT if diff else "Reply with the complete program in one ```python block."))
    return _tail(parts, nonce)


def _tail(parts: list[str], nonce: str) -> str:
    """The prompt's parts joined, with the per-child request id last (none: exactly the parts)."""
    return "\n\n".join(parts + ([f"(Request {nonce}: answer this request on its own.)"] if nonce else []))


def direction_text(name: str, what: str) -> str:
    """The direction block of a small-model prompt."""
    return f"Direction for this answer: change the {name}, that is {what}." if what else \
        f"Direction for this answer: change the {name}."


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


__all__ = ["build", "extract", "describe_change", "hook_code", "splice_function", "direction_text", "DIRECTIONS",
           "HOOK_INSTRUCTION", "SUMMARY_HEADER", "GUIDANCE_HEADER", "apply_edits", "apply_edits_tolerant", "parse_edits", "repair", "estimate_tokens",
           "compact", "strip_module_docstring", "idea_line", "MATCH_PATHS", "FUZZY_THRESHOLD", "TRIED_HEADER"]
