"""The researcher's offline library search: research/digests/*.md and the problem's hints, ranked against
a query built from the problem and the run's current stall. No network: the digests are this repo's own reading notes
on the papers, each line already citing the paper's lines, so a note that cites a digest line can be checked by hand.

    passages(problem, digests_dir)  every candidate: one digest line (a bullet, usually one idea) with its heading, plus
                                    the problem's hints; each carries its citation (the statement is not a candidate:
                                    every coder prompt already shows it, so it only shapes the query)
    search(problem, query, k)       the k best by IDF-weighted term overlap (no embedding model: offline and exact)
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ..discovery.problem import Problem

DIGESTS = Path(__file__).resolve().parents[2] / "research" / "digests"
WORD = re.compile(r"[a-z][a-z0-9\-]{2,}")
STOP = set("the and for with that this from are was were has have its into which when then than not but all any can "
           "each one two our their they them these those over per via also more most such only same other used uses "
           "use what how why where who will would could should may might about after before between both does".split())
STALL_TERMS = ("plateau", "stall", "local", "optimum", "restart", "basin", "diversity", "perturb", "anneal",
               "continuation", "symmetry", "gradient", "line search", "bound")


@dataclass(frozen=True)
class Passage:
    text: str
    source: str                  # the citation: "research/digests/x.md:L12" | "problem hints"


def words(text: str) -> list[str]:
    return [w for w in WORD.findall(text.lower()) if w not in STOP]


def passages(problem: Problem, digests_dir: str | Path = DIGESTS, hints: bool = True) -> list[Passage]:
    """hints=False (a run with hints off) leaves the problem's hints out, so a hints-on/off ablation is not contaminated."""
    out = [Passage(h, "problem hints") for h in problem.hints] if hints else []
    root = Path(digests_dir)
    for f in sorted(root.glob("*.md")) if root.is_dir() else []:
        head = ""
        try:                                             # cite the repo path (research/digests/x.md) when it is one
            rel = str(f.resolve().relative_to(DIGESTS.parents[1]))
        except ValueError:
            rel = str(f)
        for i, ln in enumerate(f.read_text(errors="replace").splitlines(), 1):
            s = ln.strip()
            if s.startswith("#"):
                head = s.lstrip("# ")
            elif len(s) > 60:
                out.append(Passage(f"{head}: {s.lstrip('-* ')}" if head else s.lstrip("-* "), f"{rel}:L{i}"))
    return out


def query(problem: Problem, facts: list[str]) -> str:
    """The problem's title and statement, the run's facts (failures, stall), and the terms of a stalled search."""
    return " ".join([problem.title, problem.describe(), *facts, *STALL_TERMS])


def search(problem: Problem, q: str, k: int = 3, digests_dir: str | Path = DIGESTS, hints: bool = True) -> list[Passage]:
    docs = passages(problem, digests_dir, hints)
    if not docs:
        return []
    bags = [set(words(d.text)) for d in docs]
    df = Counter(w for b in bags for w in b)
    idf = {w: math.log(len(docs) / n) for w, n in df.items()}
    terms = Counter(words(q))
    scored = []
    for d, b in zip(docs, bags):
        s = sum(idf.get(w, 0.0) * min(c, 2) for w, c in terms.items() if w in b) / math.sqrt(1 + len(b))
        scored.append((s, d))
    scored.sort(key=lambda sd: -sd[0])
    out = [d for s, d in scored if s > 0][:k]
    return out


__all__ = ["Passage", "passages", "query", "search", "words", "DIGESTS"]
