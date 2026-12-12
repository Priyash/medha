"""The four surviving leads as switches on the real loop's configuration (one place, shared by the CPU study
scripts/ablate_leads.py and the model-level study: expert.replay_record / scripts/run_compile.py --replay-arm).

verified knowledge = the symbolic library; the self-distilled search policy = refitting the search policy on the
system's own certified programs; the amplification margin = the 2x wake search; recency tracking = refitting on the
last 30 certified programs only (off in the reference since 9 Dec)."""

from __future__ import annotations

import dataclasses

ARMS = {
    "reference": {},
    "no-knowledge": {"symbolic_mining": False},
    "no-policy": {"search_learn": False},
    "no-amplification": {"search_wake_mult": 1},
    "amp-2x-budget": {"search_wake_mult": 1, "search_budget": 1200},
    # added after the 60-seed study (12 Dec): no wake margin, the budget raised everywhere until total evaluations
    # match the reference's (14.0M vs 9.6M without the margin; doubling the budget gave 1.79x evaluations).
    # Exploratory: the pre-registered control was amp-2x-budget, which spent 22% more than the reference.
    "amp-matched-budget": {"search_wake_mult": 1, "search_budget": 950},
    "recency": {"search_window": 30},
    "none": {"symbolic_mining": False, "search_learn": False, "search_wake_mult": 1},
}


def lead_config(arm: str = "reference", cycles: int = 20, preset: str = "kaggle"):
    """The open-ended configuration with every lead (as GPU runs use it), with one arm's switches applied."""
    from .presets import configure

    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}: one of {', '.join(ARMS)}")
    base = configure(preset, grammar="growing", all_leads=True, open_ended=True, cycles=cycles)
    return dataclasses.replace(base, **ARMS[arm])
