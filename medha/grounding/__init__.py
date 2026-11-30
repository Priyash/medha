"""Grounding: human-free ground truth for self-generated knowledge (research lead WACS, research/LEADS.md).

Medha cannot verify a fact by asking itself: on facts there is no gap between generating and
verifying. So every candidate is checked against the strongest outside signal available for it:

    tier A  execution: a sandboxed executor (or proof checker) runs the claim      -> ExecOracle
    tier B  time: a prediction made at t is resolved by sources published after t   -> TimeOracle
    tier C  corroboration: independent source *clusters* agree, nothing contradicts  -> CorpusOracle

Self-consistency (the model agreeing with itself) is not a tier: it carries no new information.

    evidence.py      Source (provenance) and Evidence (the oracle's verdict)
    independence.py  SourceClusterer: copies, translations and near-duplicates are one witness
    temporal.py      era arithmetic (Vikram Samvat, Saka, CE) and date-order checks
    oracle.py        the GroundTruthOracle interface and its three tiers
"""

from .evidence import TIERS, VERDICTS, Evidence, Source
from .independence import SourceClusterer
from .oracle import CorpusOracle, ExecOracle, GroundTruthOracle, TimeOracle
from .temporal import TemporalCheck, ce_to_saka, ce_to_vikram, saka_to_ce, vikram_to_ce

__all__ = ["Source", "Evidence", "TIERS", "VERDICTS", "SourceClusterer", "GroundTruthOracle", "ExecOracle",
           "CorpusOracle", "TimeOracle", "TemporalCheck", "ce_to_saka", "saka_to_ce", "ce_to_vikram", "vikram_to_ce"]
