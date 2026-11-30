"""Model-written tests may only REJECT, and only when the reference confirms the failure.

Studies of LLM-written tests find their expected outputs (oracles) are often wrong, so a failing model
test is replayed against the reference: the candidate is rejected only if the reference also
disagrees with it on that input. A passing model test admits nothing.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class FilterReport:
    rejected: bool = False
    confirmed: list = field(default_factory=list)     # inputs where candidate != reference
    oracle_errors: int = 0                             # model tests whose expected output was wrong


class ModelTestFilter:
    def __init__(self, executor):
        self.executor = executor

    def check(self, candidate_src: str, reference_src: str, model_tests) -> FilterReport:
        """model_tests: [(input list, expected output)] written by the model."""
        rep = FilterReport()
        if not model_tests:
            return rep
        xs = [list(x) for x, _ in model_tests]
        got = self.executor.run(candidate_src, xs) or [None] * len(xs)
        ref = self.executor.run(reference_src, xs) or [None] * len(xs)
        for (x, expected), g, r in zip(model_tests, got, ref):
            if expected != r:
                rep.oracle_errors += 1
            if g != expected and g != r:
                rep.confirmed.append(x)
        rep.rejected = bool(rep.confirmed)
        return rep
