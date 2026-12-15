"""The registry of discovery problems: one module per problem family, one class per problem."""

from __future__ import annotations

from ..problem import Problem
from .autocorrelation import Autocorrelation62

PROBLEMS: dict[str, Problem] = {p.key: p for p in (Autocorrelation62(),)}


def get(key: str) -> Problem:
    try:
        return PROBLEMS[key]
    except KeyError:
        raise ValueError(f"unknown problem {key!r}; known: {sorted(PROBLEMS)}") from None


__all__ = ["PROBLEMS", "get"]
