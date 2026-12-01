"""The Certified Library Commons (backup lead to CAC-G, reports/CAC at scale.md section 3).

Many instances share admitted abstractions, not gradients. A contribution enters the commons only if >= k
OTHER instances re-verify its gain on their own validation streams (compute-matched, by their own
`validate`). Provenance is signed by instance and parents; revoking a helper removes it and every
descendant, everywhere. R_AI(h) counts later admissions that call or derive from h: the commons is
supercritical when the mean R_AI exceeds 1.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Contribution:
    name: str
    code: str
    instance: str
    parents: tuple = ()
    endorsements: list = field(default_factory=list)


class CertifiedCommons:
    def __init__(self, validators: dict, k: int = 2):
        """validators: instance -> fn(contribution) -> bool (gain re-verified on that instance's stream)."""
        self.validators, self.k = dict(validators), k
        self.admitted: dict[str, Contribution] = {}
        self.revoked: set = set()
        self.rejected: list = []

    def submit(self, c: Contribution) -> bool:
        if c.name in self.admitted or c.name in self.revoked:
            return False
        if any(p in self.revoked or p not in self.admitted for p in c.parents):
            self.rejected.append((c.name, "parent revoked or unknown"))
            return False
        for inst, validate in self.validators.items():
            if inst != c.instance and validate(c):
                c.endorsements.append(inst)
        if len(c.endorsements) < self.k:
            self.rejected.append((c.name, f"{len(c.endorsements)} < k={self.k} independent replications"))
            return False
        self.admitted[c.name] = c
        return True

    def descendants(self, name: str) -> set:
        out, frontier = set(), {name}
        while frontier:
            nxt = {c.name for c in self.admitted.values() if set(c.parents) & frontier} - out
            out |= nxt
            frontier = nxt
        return out

    def revoke(self, name: str) -> set:
        gone = {name} | self.descendants(name)
        for n in gone:
            self.admitted.pop(n, None)
        self.revoked |= gone
        return gone

    def r_ai(self, name: str) -> int:
        return len(self.descendants(name))

    def supercritical(self) -> tuple[float, bool]:
        if not self.admitted:
            return 0.0, False
        mean = sum(self.r_ai(n) for n in self.admitted) / len(self.admitted)
        return mean, mean > 1
