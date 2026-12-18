"""Near-duplicate rejection before evaluation (ShinkaEvolve's novelty filter, CPU-only and without an embedding model).

A small model asked to "change the method" often returns its parent with a constant nudged, a comment rewritten or the
code reformatted. Evaluating such a child spends a sandbox slot, and archiving it fills the island with clones that
selection then keeps picking. `NoveltyFilter` rejects a child whose code is a near-duplicate of a program already in the
archive (or of a sibling accepted earlier in the same batch), before any evaluation.

How two programs are compared:
    normalise    parse and unparse (comments, formatting and docstrings go), then tokenise; every number becomes "<num>"
                 and every string literal "<str>", so a constant-only change counts as no change at all. Code that does
                 not parse falls back to its raw tokens (comments dropped).
    similarity   difflib's ratio over the two token sequences (1.0: the same structure). quick_ratio, an upper bound, is
                 checked first so most pairs cost a multiset comparison only.

A child is a near-duplicate when its similarity to some archived program is >= the threshold. For a program of ~1000
tokens, a threshold of 0.995 rejects changes of fewer than ~10 structural tokens (a constant, a renamed comment, a
reordered blank line) and keeps a new line of logic. Only valid archived programs count: a small fix of a failed program
(the orchestrator's debugger asks for exactly that) is not a duplicate of the failure.
"""

from __future__ import annotations

import ast
import difflib
import io
import re
import tokenize

NEAR_DUPLICATE = "near-duplicate"      # the reason prefix (the ledger counts failures by the text before ':')
_SKIP = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENCODING,
         tokenize.ENDMARKER}


def _strip_docstrings(tree: ast.AST) -> ast.AST:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant) \
                    and isinstance(first.value.value, str):
                node.body = node.body[1:] or [ast.Pass()]
    return tree


def tokens(code: str) -> list[str]:
    """The normalised token sequence of a program (see the module docstring)."""
    try:
        src = ast.unparse(_strip_docstrings(ast.parse(code)))
    except (SyntaxError, ValueError, RecursionError):
        src = code
    out = []
    try:
        for t in tokenize.generate_tokens(io.StringIO(src).readline):
            if t.type in _SKIP:
                continue
            out.append("<num>" if t.type == tokenize.NUMBER else "<str>" if t.type == tokenize.STRING else t.string)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        out = re.findall(r"[A-Za-z_]\w*|\d+\.?\d*(?:[eE][-+]?\d+)?|\S", re.sub(r"#[^\n]*", "", code))
        out = ["<num>" if s[0].isdigit() else s for s in out]
    return out


def similarity(a: list[str] | str, b: list[str] | str) -> float:
    """difflib ratio of two normalised token sequences (code strings are normalised first)."""
    a = tokens(a) if isinstance(a, str) else a
    b = tokens(b) if isinstance(b, str) else b
    if not a and not b:
        return 1.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


class NoveltyFilter:
    """Remembers the normalised tokens of every program it has seen (by id), so each comparison tokenises only the child."""

    def __init__(self, threshold: float, view=None):
        """view: for a framed problem, the editable part of a program (Problem.program_view); only it is compared."""
        if not 0 < threshold <= 1:
            raise ValueError("the novelty threshold is a similarity in (0, 1]")
        self.threshold = threshold
        self.view = view
        self._cache: dict[int, list[str]] = {}
        self.checked = self.rejected = 0

    def _tokens(self, code: str) -> list[str]:
        return tokens(self.view(code) if self.view is not None else code)

    def _toks(self, pid: int, code: str) -> list[str]:
        if pid not in self._cache:
            self._cache[pid] = self._tokens(code)
        return self._cache[pid]

    def closest(self, code: str, pool: list[tuple[object, list[str]]], first: bool = False) -> tuple[object, float]:
        """(key, similarity) of the pool entry most similar to `code` at or above the threshold (first: the first one
        found at or above it, which is all a rejection needs); (None, best seen) if none."""
        sm = difflib.SequenceMatcher(None, autojunk=False)
        sm.set_seq2(self._tokens(code))           # seq2 is the indexed side: index the child once, scan the pool
        best_key, best = None, 0.0
        for key, toks in pool:
            sm.set_seq1(toks)
            if sm.real_quick_ratio() < self.threshold or sm.quick_ratio() < self.threshold:
                continue
            r = sm.ratio()
            if r > best:
                best_key, best = key, r
                if r >= 1.0 or (first and r >= self.threshold):
                    break
        return (best_key, best) if best >= self.threshold else (None, best)

    def check(self, programs, kids) -> dict[int, str]:
        """{index in kids: reason} for every child that is a near-duplicate of a valid program in `programs` or of a
        sibling accepted before it. Children with a reason already (k.reason) or no code are skipped."""
        valid = [p for p in programs if p.valid and p.code]
        out: dict[int, str] = {}
        accepted: list[tuple[object, list[str]]] = []
        for i, k in enumerate(kids):
            if k.code is None or k.reason:
                continue
            self.checked += 1
            # the parent first, then siblings, then the archive newest first: the likeliest duplicates are met early
            par = [p for p in valid if p.id == k.parent]
            rest = [p for p in reversed(valid) if p.id != k.parent]
            pool = [(p.id, self._toks(p.id, p.code)) for p in par] + accepted + \
                   [(p.id, self._toks(p.id, p.code)) for p in rest]
            key, sim = self.closest(k.code, pool, first=True)
            if key is not None:
                self.rejected += 1
                what = f"program {key}" if isinstance(key, int) else str(key)
                out[i] = f"{NEAR_DUPLICATE}: of {what} (similarity {sim:.4f})"
            else:
                accepted.append(("a sibling in this generation", self._tokens(k.code)))
        return out


def near_duplicate_share(programs, threshold: float = 0.995, view=None) -> dict:
    """Post-hoc, for any finished run (an A/B arm with the filter off as well as on): of the LLM children (patch full or
    diff) that produced code, how many were near-duplicates of an earlier valid program (or already rejected as one)."""
    f = NoveltyFilter(threshold, view=view)
    kids = [p for p in programs if p.patch in ("full", "diff") and p.code]
    dup = 0
    for p in kids:
        if p.reason.startswith(NEAR_DUPLICATE):
            dup += 1
            continue
        earlier = [(q.id, f._toks(q.id, q.code)) for q in programs[: p.id] if q.valid and q.code]
        earlier.sort(key=lambda e: (e[0] != p.parent, -e[0]))            # the parent first, then newest first
        if f.closest(p.code, earlier, first=True)[0] is not None:
            dup += 1
    return {"children_with_code": len(kids), "near_duplicates": dup, "share": dup / max(1, len(kids)),
            "threshold": threshold}


__all__ = ["NoveltyFilter", "NEAR_DUPLICATE", "tokens", "similarity", "near_duplicate_share"]
