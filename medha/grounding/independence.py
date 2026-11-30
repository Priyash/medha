"""Counting witnesses, not documents.

Truth discovery's main failure mode is copying: a wrong value repeated by many dependent sources
outvotes a right one. So sources are merged into clusters (union-find) when they share a publisher
or a lineage, when one translates another, or when their texts are near-duplicates (word-shingle
Jaccard). The oracle then counts clusters.
"""

from __future__ import annotations

import re


def shingles(text: str, n: int = 3) -> set:
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i:i + n]) for i in range(max(1, len(words) - n + 1))} if words else set()


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


class SourceClusterer:
    def __init__(self, near_duplicate: float = 0.6, shingle: int = 3):
        self.near_duplicate, self.shingle = near_duplicate, shingle

    def clusters(self, sources) -> dict:
        """uid -> cluster id (the smallest uid in the cluster, so the labelling is deterministic)."""
        sources = list(sources)
        parent = {s.uid: s.uid for s in sources}

        def find(u):
            while parent[u] != u:
                parent[u] = parent[parent[u]]
                u = parent[u]
            return u

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)

        by_key: dict = {}
        for s in sources:
            for key in (("pub", s.publisher), ("lin", s.lineage)):
                if key[1]:
                    if key in by_key:
                        union(s.uid, by_key[key])
                    else:
                        by_key[key] = s.uid
            if s.translated_from in parent:
                union(s.uid, s.translated_from)
        sh = {s.uid: shingles(s.text, self.shingle) for s in sources}
        for i, a in enumerate(sources):
            for b in sources[i + 1:]:
                if jaccard(sh[a.uid], sh[b.uid]) >= self.near_duplicate:
                    union(a.uid, b.uid)
        return {u: find(u) for u in parent}
