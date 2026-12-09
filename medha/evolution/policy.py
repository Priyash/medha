"""Deciding what to learn: turn raw episodes into verified, prioritised learning candidates.

No labels are used. The frozen original model reads each episode in its context and answers the
episode's questions itself (the same teacher dream distillation uses). From those self-derived
answers the policy decides, per subject:

    known       the closed-book model already gives the teacher's answer -> nothing to learn
    contested   trusted sources disagree -> do not learn either version (abstain)
    untrusted   only quarantined sources -> never learned
    gap         the model does not know it, sources agree -> a candidate, ranked by
                support (independent agreeing sources) and expected learning progress
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from ..consolidation import Item, in_context
from ..inference import Decoder


@dataclass
class Candidate:
    subject: str                 # what the memory is about (its first question)
    item: Item                   # one representative memory: context + questions
    answer: str                  # the self-derived answer all supporting sources agree on
    support: int                 # independent trusted sources that agree
    status: str                  # gap | known | contested | untrusted
    episodes: list = field(default_factory=list)
    evidence: object = None      # the oracle's Evidence, when a GroundedPolicy decided it

    @property
    def priority(self) -> float:
        # more independent support -> more likely true; ties broken by recency (later episodes first)
        return self.support + 1e-3 * max((e.t for e in self.episodes), default=0)


class ConsolidationPolicy:
    def __init__(self, teacher, student, min_support: int = 1):
        """teacher: the frozen original model; student: the current model (closed book)."""
        self.teacher, self.student, self.min_support = Decoder(teacher), Decoder(student), min_support

    def candidates(self, episodes) -> list[Candidate]:
        by_subject = defaultdict(list)
        for ep in episodes:
            by_subject[ep.item.queries[0][0]].append(ep)
        out = []
        for subject, eps in by_subject.items():
            trusted = [e for e in eps if e.trusted]
            if not trusted:
                out.append(Candidate(subject, eps[0].item, "", 0, "untrusted", eps))
                continue
            answers = [self._read(e) for e in trusted]
            votes = defaultdict(list)
            for e, a in zip(trusted, answers):
                votes[a].append(e)
            if len(votes) > 1:
                out.append(Candidate(subject, trusted[0].item, "", 0, "contested", eps))
                continue
            answer, support = answers[0], len(trusted)
            known = self._closed_book(subject) == answer
            status = "known" if known else ("gap" if support >= self.min_support else "weak")
            out.append(Candidate(subject, trusted[-1].item, answer, support, status, eps))
        return sorted(out, key=lambda c: -c.priority)

    def _read(self, ep) -> str:
        text, _ = self.teacher.answer(in_context(ep.item.context, ep.item.queries[0][0]))
        return text

    def _closed_book(self, prompt: str) -> str:
        text, _ = self.student.answer(prompt)
        return text


class GroundedPolicy(ConsolidationPolicy):
    """CSE triage with the decision delegated to a ground-truth oracle (research lead WACS).

    The frozen teacher still reads each source (label-free), but agreement is now counted in
    independent source clusters (medha/grounding), so copies, translations and synthetic text can no
    longer manufacture support. The written answer is the oracle's, from a source that backs it.
    reader(ep) -> answer overrides the teacher read (extracted claims, or tests).
    """

    def __init__(self, teacher, student, oracle, reader=None):
        super().__init__(teacher, student)
        self.oracle, self.reader = oracle, reader

    def candidates(self, episodes) -> list[Candidate]:
        from ..grounding import Source

        by_subject = defaultdict(list)
        for ep in episodes:
            by_subject[ep.item.queries[0][0]].append(ep)
        out = []
        for subject, eps in by_subject.items():
            claims = [(Source.from_episode(e), self.reader(e) if self.reader else self._read(e)) for e in eps]
            ev = self.oracle.check(claims)
            status = ev.verdict
            if status == "known" and self._closed_book(subject) != ev.answer:
                status = "gap"  # verified, and not yet in the model: a candidate to learn
            backing = [e for e, (s, _) in zip(eps, claims) if s.uid in set(ev.provenance)] or eps
            item = backing[-1].item
            item = (Item(item.context, [(p, ev.answer) for p, _ in item.queries], getattr(item, "subject", None))
                    if ev.answer else item)
            out.append(Candidate(subject, item, ev.answer, ev.clusters, status, eps, ev))
        return sorted(out, key=lambda c: -c.priority)
