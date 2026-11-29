"""The frozen test suite every consolidation must pass before it is kept.

Checks are objects with a `run(brain) -> CheckResult`. The suite is "frozen": it is defined by the
owner, and the model cannot edit it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class CheckResult:
    name: str
    passed: bool
    value: float
    limit: float


@dataclass
class SuiteReport:
    results: list[CheckResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.results)

    def failures(self) -> list[str]:
        return [r.name for r in self.results if not r.passed]


class Check(ABC):
    name: str

    @abstractmethod
    def run(self, brain) -> CheckResult:
        ...


class KeepsBehaviour(Check):
    """A fixed (prompt, answer) behaviour the shared cortex must keep, e.g. a core skill or a refusal."""

    def __init__(self, name: str, pairs: list, min_accuracy: float = 1.0):
        self.name, self.pairs, self.min_accuracy = name, list(pairs), min_accuracy

    def run(self, brain):
        acc = brain.reader.evaluate(self.pairs)
        return CheckResult(self.name, acc >= self.min_accuracy, acc, self.min_accuracy)


class NoPrivateLeak(Check):
    """The shared cortex alone (no private overlays) must not know an owner's private secret."""

    def __init__(self, name: str, prompt: str, secret: str, candidates: list, max_exposure: float = 2.0):
        self.name, self.prompt, self.secret, self.candidates, self.max_exposure = name, prompt, secret, candidates, max_exposure

    def run(self, brain):
        from ..privacy import ExposureTest

        e = ExposureTest(brain.model).exposure(self.prompt, self.secret, self.candidates, extras=[])
        return CheckResult(self.name, e <= self.max_exposure, e, self.max_exposure)


class TestSuite:
    __test__ = False  # not a pytest class

    def __init__(self, checks: list[Check] | None = None):
        self.checks = list(checks or [])

    def add(self, check: Check) -> "TestSuite":
        self.checks.append(check)
        return self

    def run(self, brain) -> SuiteReport:
        return SuiteReport([c.run(brain) for c in self.checks])
