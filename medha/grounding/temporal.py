"""Temporal consistency: arithmetic invariants that need no human.

Era conversions (approximate by a year at the new-year boundary, so checks allow +-1):
    Vikram Samvat = CE + 57 (CE + 56 before the VS new year),  Saka = CE - 78 (CE - 79 before it).
"""

from __future__ import annotations

import re


def ce_to_vikram(ce: int) -> int:
    return ce + 57


def vikram_to_ce(vs: int) -> int:
    return vs - 57


def ce_to_saka(ce: int) -> int:
    return ce - 78


def saka_to_ce(saka: int) -> int:
    return saka + 78


_ERA = {"ce": lambda y: y, "ad": lambda y: y, "bce": lambda y: -y, "bc": lambda y: -y,
        "vs": vikram_to_ce, "vikram samvat": vikram_to_ce, "saka": saka_to_ce, "shaka": saka_to_ce}
_YEAR = re.compile(r"(\d{1,4})\s*(bce|bc|ce|ad|vs|vikram samvat|saka|shaka)?\b", re.I)


def years(text: str) -> list[int]:
    """Every year mentioned in the text, converted to CE (unmarked years are taken as CE)."""
    return [_ERA[(era or "ce").lower()](int(y)) for y, era in _YEAR.findall(text)]


class TemporalCheck:
    """Validators for dated claims. Each returns an error message, or "" if the claim is consistent."""

    @staticmethod
    def same_year(a: str, b: str, slack: int = 1) -> str:
        """Two statements of one date, possibly in different eras, must agree (e.g. '1947 CE' vs '2004 VS')."""
        ya, yb = years(a), years(b)
        if ya and yb and abs(ya[0] - yb[0]) > slack:
            return f"dates disagree: {ya[0]} CE vs {yb[0]} CE"
        return ""

    @staticmethod
    def ordered(start: str, end: str) -> str:
        """A span cannot end before it starts (a reign, a life, a dynasty)."""
        ys, ye = years(start), years(end)
        if ys and ye and ye[0] < ys[0]:
            return f"ends ({ye[0]} CE) before it starts ({ys[0]} CE)"
        return ""

    @staticmethod
    def stable(snapshots: list[str]) -> str:
        """The same claim read from successive corpus snapshots must not drift."""
        vals = {tuple(years(s)) or s.strip().lower() for s in snapshots}
        return "" if len(vals) <= 1 else f"claim drifted across snapshots: {sorted(map(str, vals))}"
