"""Finding the episode a question is about.

Character n-grams of each word (any script: \\w matches Bengali, Devanagari, Latin...), so the
question's template punctuation does not dilute the match.
"""

from __future__ import annotations

import re

from .episode import Episode

_WORD = re.compile(r"\w+", re.UNICODE)


class NgramRetriever:
    def __init__(self, n: int = 3):
        self.n = n

    def grams(self, text: str) -> set[str]:
        out = set()
        for w in _WORD.findall(text.lower()):
            w = f" {w} "
            out.update(w[i : i + self.n] for i in range(max(1, len(w) - self.n + 1)))
        return out

    def score(self, query: str, ep: Episode) -> float:
        """Share of the query's n-grams that also appear in the episode (containment, 0..1)."""
        q = self.grams(query)
        return len(q & self.grams(ep.context)) / max(1, len(q))

    def best(self, query: str, episodes: list[Episode]) -> tuple[Episode | None, float]:
        best, best_score = None, 0.0
        for ep in episodes:
            s = self.score(query, ep)
            if s > best_score:
                best, best_score = ep, s
        return best, best_score
