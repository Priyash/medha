"""Ground-truth oracles. The loop that learns can read their verdicts but never modify them."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict

from .evidence import Evidence, Source
from .independence import SourceClusterer


class GroundTruthOracle(ABC):
    tier: str = ""

    @abstractmethod
    def check(self, *args, **kwargs) -> Evidence: ...


class ExecOracle(GroundTruthOracle):
    """Tier A: a program claim is true iff the sandboxed executor says it passes every case."""

    tier = "A"

    def __init__(self, executor=None):
        from ..compounding.sandbox import Executor

        self.executor = executor or Executor()

    def check(self, src: str, cases, library_src: str = "", library_names=()) -> Evidence:
        v = self.executor.verify(src, cases, library_src, library_names)
        if v.ok:
            return Evidence("known", "A", answer=src, confidence=1.0, reason=f"{v.passed}/{v.total} cases")
        return Evidence("untrusted", None, reason=v.reason or f"{v.passed}/{v.total} cases")


class CorpusOracle(GroundTruthOracle):
    """Tier C: an answer is known when >= k independent source clusters support it and nothing
    independent of comparable weight contradicts it.

    claims: [(Source, answer)], the answer each source gives (read by the frozen teacher, or extracted).
    Translations, synthetic text and quarantined sources are recorded but never counted as witnesses.
    `count="documents"` is the ablation (naive document voting) the pre-registered test compares against.
    """

    tier = "C"

    def __init__(self, k: int = 2, contradiction: float = 0.5, min_langs: int = 1, validators=(),
                 clusterer: SourceClusterer | None = None, count: str = "clusters"):
        if count not in ("clusters", "documents"):
            raise ValueError("count must be 'clusters' or 'documents'")
        self.k, self.contradiction, self.min_langs = k, contradiction, min_langs
        self.validators, self.count = list(validators), count
        self.clusterer = clusterer or SourceClusterer()

    def check(self, claims) -> Evidence:
        claims = [(s, a) for s, a in claims if a and a.strip()]  # exact strings vote; empty answers abstain
        if not claims:
            return Evidence("gap", reason="no source answers it")
        witnesses = [(s, a) for s, a in claims if s.witness]
        if not witnesses:
            return Evidence("untrusted", reason="only quarantined, translated or synthetic sources")
        cluster = self.clusterer.clusters([s for s, _ in claims])
        support = defaultdict(set)
        for s, a in witnesses:
            support[a].add(cluster[s.uid] if self.count == "clusters" else s.uid)
        ranked = sorted(support, key=lambda a: (-len(support[a]), a))
        best, n = ranked[0], len(support[ranked[0]])
        against = max((len(support[a]) for a in ranked[1:]), default=0)
        backers = [s for s, a in witnesses if a == best]
        langs = tuple(sorted({s.lang for s in backers}))
        ev = Evidence("known", "C", answer=best, clusters=n, against=against, langs=langs,
                      provenance=sorted(s.uid for s in backers))
        if against and against >= max(1.0, self.contradiction * n):
            ev.verdict, ev.tier, ev.reason = "contested", None, f"{n} clusters for, {against} against"
        elif n < self.k:
            ev.verdict, ev.tier, ev.reason = "untrusted", None, f"{n} independent cluster(s) < k={self.k}"
        elif len(langs) < self.min_langs:
            ev.verdict, ev.tier, ev.reason = "untrusted", None, f"witnesses in {len(langs)} language(s)"
        else:
            for validate in self.validators:
                err = validate(best)
                if err:
                    ev.verdict, ev.tier, ev.reason = "contested", None, err
                    break
        ev.confidence = n / (n + against + 1.0) if ev.tier else 0.0
        return ev


class TimeOracle(GroundTruthOracle):
    """Tier B: a forecast made at time t is scored by what sources published after t + horizon report.

    Timestamp hygiene: the forecast may only have read sources up to t (enforced by `ask`), and only
    sources published after t + horizon may resolve it. Resolution itself is a CorpusOracle verdict
    over those later sources, so a single outlet cannot resolve a question alone.
    """

    tier = "B"

    def __init__(self, horizon: int, resolver: CorpusOracle | None = None):
        self.horizon, self.resolver = horizon, resolver or CorpusOracle(k=2)
        self.open: dict = {}

    def ask(self, qid: str, outcomes, probs, t: int, read: list[Source] = ()) -> None:
        late = [s.uid for s in read if s.t > t]
        if late:
            raise ValueError(f"forecast {qid} read sources from its future: {late}")
        total = sum(probs)
        self.open[qid] = (list(outcomes), [p / total for p in probs], t)

    def check(self, qid: str, claims) -> Evidence:
        outcomes, probs, t = self.open[qid]
        usable = [(s, a) for s, a in claims if s.t > t + self.horizon]
        ev = self.resolver.check(usable)
        if ev.verdict != "known" or ev.answer not in outcomes:
            return Evidence("gap" if not usable else ev.verdict if ev.verdict != "known" else "untrusted",
                            reason=ev.reason or "unresolved")
        brier = sum((p - (o == ev.answer)) ** 2 for o, p in zip(outcomes, probs))
        del self.open[qid]
        return Evidence("known", "B", answer=ev.answer, clusters=ev.clusters, against=ev.against, langs=ev.langs,
                        provenance=ev.provenance, confidence=1.0 - brier / 2, reason=f"brier={brier:.3f}")
