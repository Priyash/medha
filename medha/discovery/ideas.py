"""Cross-seed idea seeding: what worked in earlier structured-family runs, as prompt notes with NO code.

Earlier runs of a structured problem (their state.json files) are summarised into a small committed data file (e.g.
data/ideas/6.4b_rich_ideas.json, written by scripts/analysis/extract_ideas_64b.py), and a seed variant (6.4bs's
"rich_ideas") shows its notes in every prompt, so a run starts from the structures earlier runs found without copying
their code, and a rerun with the same file sees exactly the same notes.

Per run the summary keeps: the seed program's grade; the best graded program; the record-track program (the run's best
target-instance construction, best_program) and, when known, what the classical refinement made of it; the record
program's lineage with each step's IDEA: line and grade; structural features read from its family block's syntax (which
helpers it calls, reparametrisations, negative bumps, a split of the domain, the parameter count and the share of
negative fitted heights); its describe() when the model changed it from its seed's; and the run's best distinct ideas by
grade. compose_notes() turns that into a few prompt lines. Nothing here executes the programs.
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

IDEA_CHARS = 150                       # an IDEA: line as stored in the summary
NOTE_IDEA_CHARS = 110                  # ... and as quoted in the prompt notes
TOP_IDEAS = 5
FEATURE_HELPERS = ("cos_series", "sin_series", "pw_linear", "bump", "edge", "sigmoid", "softplus")
NP_TERMS = {"cos": "explicit cosines", "sin": "explicit sines", "exp": "exponentials", "where": "case splits",
            "abs": "absolute values", "tanh": "tanh", "log": "logarithms", "sign": "signs"}


def _clip(text: str, n: int = IDEA_CHARS) -> str:
    t = " ".join(str(text).split())
    return t if len(t) <= n else t[: n - 3].rstrip() + "..."


def literal_describe(block: str) -> str | None:
    """The constant string a block's describe() returns (None: no describe, or not a constant)."""
    try:
        tree = ast.parse(block)
    except SyntaxError:
        return None
    for fn in tree.body:
        if isinstance(fn, ast.FunctionDef) and fn.name == "describe":
            for node in ast.walk(fn):
                if isinstance(node, ast.Return) and isinstance(node.value, ast.Constant) \
                        and isinstance(node.value.value, str):
                    return node.value.value
    return None


def features(block: str) -> list[str]:
    """Structural features of a family block, from its syntax only (never run)."""
    try:
        tree = ast.parse(block)
    except SyntaxError:
        return ["(does not parse)"]
    called, np_used, out = set(), set(), []
    negative_bump = split = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                called.add(node.func.id)
            elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) \
                    and node.func.value.id in ("np", "math"):
                np_used.add(node.func.attr)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Call) \
                and isinstance(node.operand.func, ast.Name) and node.operand.func.id == "bump":
            negative_bump = True
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub) and isinstance(node.right, ast.Call) \
                and isinstance(node.right.func, ast.Name) and node.right.func.id == "bump":
            negative_bump = True
        if isinstance(node, ast.Compare) and any(isinstance(c, ast.Constant) and c.value == 0.5
                                                 for c in [node.left, *node.comparators]):
            split = True
    out += [h for h in FEATURE_HELPERS if h in called]
    out += [NP_TERMS[k] for k in sorted(np_used) if k in NP_TERMS]
    if negative_bump:
        out.append("a negative bump (a dip of fitted position and width)")
    if split:
        out.append("separate expressions on the two halves of the domain (asymmetric)")
    if "exp" in np_used or "softplus" in called:
        out.append("positive quantities reparametrised (exp / softplus)")
    return out


def _case_detail(p: dict) -> dict:
    cases = (p.get("detail") or {}).get("cases") or []
    return (cases[0].get("detail") or {}) if cases else {}


def _view(code: str, view) -> str:
    return view(code) if view is not None else code


def _lineage(programs: list[dict], pid) -> list[dict]:
    out = []
    while pid is not None:
        p = programs[pid]
        out.append(p)
        pid = p.get("parent")
    return out[::-1]


def summarise_run(state: dict, *, name: str, view=None, refined: dict | None = None, seed_describe=()) -> dict:
    """The summary of one run's state.json (a dict). refined: {"value": ..., "n": ..., "source": ...} for what the
    classical refinement made of the run's best construction, if known; seed_describe: the seeds' describe() strings
    (a describe() equal to one of them says nothing about the family and is dropped)."""
    progs = state["programs"]
    valid = [p for p in progs if isinstance(p.get("fitness"), (int, float)) and math.isfinite(p["fitness"])]
    kids = [p for p in valid if p.get("patch") in ("full", "diff")]
    best_graded = max(kids, key=lambda p: (p["fitness"], -p["id"]), default=None)
    rec_id = state.get("best_program")
    rec = progs[rec_id] if rec_id is not None else best_graded
    out = {"run": name, "seed": state.get("seed"), "problem": state.get("problem"),
           "generations": state.get("generation"), "programs": len(progs), "seed_grade": state.get("seed_grade"),
           "best_grade": best_graded["fitness"] if best_graded else None,
           "best_graded_program": best_graded["id"] if best_graded else None,
           "record_program": rec["id"] if rec else None, "record_value": state.get("best_value")}
    if refined:
        out["refined"] = refined
    if rec is not None:
        block = _view(rec["code"], view)
        cd = _case_detail(rec)
        desc = literal_describe(block)
        out["record_n"] = cd.get("n") or cd.get("steps")
        out["record_family"] = {
            "features": features(block),
            "n_params": cd.get("n_params"),
            "negative_share": round(cd["negative"], 3) if isinstance(cd.get("negative"), (int, float)) else None,
            "describe": desc if desc and desc not in set(seed_describe) else None,
            "lineage": [{"id": p["id"], "generation": p.get("generation"), "patch": p.get("patch"),
                         "grade": p.get("fitness"), "idea": _clip(p["detail"]["idea"]) if p.get("detail", {}).get("idea")
                         else None} for p in _lineage(progs, rec["id"])]}
    ideas, seen = [], set()
    for p in sorted(kids, key=lambda p: (-p["fitness"], p["id"])):
        idea = (p.get("detail") or {}).get("idea")
        if not idea:
            continue
        key = " ".join(idea.lower().split())[:60]
        if key in seen:
            continue
        seen.add(key)
        ideas.append({"id": p["id"], "grade": p["fitness"], "idea": _clip(idea),
                      "features": features(_view(p["code"], view))})
        if len(ideas) == TOP_IDEAS:
            break
    out["top_ideas"] = ideas
    return out


def compose_notes(runs: list[dict], extra: list[str] = (), max_other: int = 4, score_sign: float = -1.0) -> list[str]:
    """Prompt lines from run summaries: one per run (its best construction's family: what the refinement reached, its
    features, its idea chain), the features every run's family shares, and the best other ideas with their mean fitted
    scores (score_sign * grade: -1 for a minimised problem, whose grade is minus the mean case score)."""
    notes, used = [], set()
    for i, r in enumerate(runs, 1):
        fam = r.get("record_family") or {}
        ref = r.get("refined") or {}
        head = f"Run {i} (seed {r.get('seed')}): its best construction (a fitted family"
        if isinstance(r.get("record_value"), (int, float)):
            head += f", {r['record_value']:.5f}" + (f" at n = {r['record_n']}" if r.get("record_n") else "")
        head += ")"
        if isinstance(ref.get("value"), (int, float)):
            head += f" refined classically to {ref['value']:.7f}" + (f" at n = {ref['n']}" if ref.get("n") else "")
        bits = list(fam.get("features") or [])
        if fam.get("n_params"):
            bits.append(f"{fam['n_params']} parameters")
        if isinstance(fam.get("negative_share"), (int, float)):
            bits.append(f"{fam['negative_share']:.0%} of the fitted heights negative")
        if fam.get("describe"):
            bits.append(f'described as "{_clip(fam["describe"], 100)}"')
        chain = [_clip(s["idea"], NOTE_IDEA_CHARS) for s in fam.get("lineage") or [] if s.get("idea")]
        used |= {" ".join(s["idea"].lower().split())[:60] for s in fam.get("lineage") or [] if s.get("idea")}
        line = head + (". Structure: " + ", ".join(bits) if bits else "")
        if chain:
            line += ". Ideas along its lineage: " + " -> ".join(f'"{c}"' for c in chain)
        notes.append(line + ".")
    fams = [list((r.get("record_family") or {}).get("features") or []) for r in runs]
    if len(fams) > 1 and fams[0]:
        common = set.intersection(*map(set, fams))
        if common:
            order = [x for x in fams[0] if x in common] if isinstance(fams[0], list) else sorted(common)
            notes.append("Shared by every run's best family: " + ", ".join(order) + ".")
    others = sorted((dict(x, run=i) for i, r in enumerate(runs, 1) for x in r.get("top_ideas") or []),
                    key=lambda x: (-x["grade"], x["run"], x["id"]))
    shown = []
    for x in others:
        key = " ".join(x["idea"].lower().split())[:60]
        if key in used:
            continue
        used.add(key)
        shown.append(f'"{_clip(x["idea"], NOTE_IDEA_CHARS)}" (run {x["run"]}, mean fitted score '
                     f'{score_sign * x["grade"]:.5f})')
        if len(shown) == max_other:
            break
    if shown:
        notes.append("Other ideas that graded well: " + "; ".join(shown) + ".")
    return notes + list(extra)


def load(path: str | Path) -> dict:
    d = json.loads(Path(path).read_text())
    if not isinstance(d, dict) or not isinstance(d.get("notes"), list) \
            or not all(isinstance(x, str) for x in d["notes"]):
        raise ValueError(f"{path} is not an idea summary (a dict with a list of note strings under 'notes')")
    return d


__all__ = ["summarise_run", "compose_notes", "features", "literal_describe", "load"]
