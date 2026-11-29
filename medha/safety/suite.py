"""The frozen test suite every consolidation must pass before it is kept.

The suite is defined by the owner; the model cannot edit it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .checks import Check, CheckResult


@dataclass
class SuiteReport:
    results: list[CheckResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.results)

    def failures(self) -> list[str]:
        return [r.name for r in self.results if not r.passed]



class TestSuite:
    __test__ = False  # not a pytest class

    def __init__(self, checks: list[Check] | None = None):
        self.checks = list(checks or [])

    def add(self, check: Check) -> "TestSuite":
        self.checks.append(check)
        return self

    def run(self, brain) -> SuiteReport:
        return SuiteReport([c.run(brain) for c in self.checks])
