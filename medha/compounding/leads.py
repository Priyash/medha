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
    # added on 12 Dec for the diagnosis (scripts/diagnose_leads.py); every one exploratory:
    #   recency-100/-300   the recency window's dose-response: if a 30-program window hurts because it forgets the
    #                      shallow programs and collapses the policy onto long macros, a longer one should hurt less
    #   macro-24           macros up to 24 steps (a whole routine; the reference caps a macro at 12)
    #   mine-32            32 mined candidates a cycle for the admission test to judge (the reference proposes 8)
    #   world-slow         the world adds 1 routine a cycle, not 2: does the plateau move with the world's speed?
    "recency-100": {"search_window": 100},
    "recency-300": {"search_window": 300},
    "macro-24": {"macro_max_len": 24},
    "mine-32": {"mine_k": 32},
    "world-slow": {"world_grow": 1},
    #   fresh              the curriculum re-tests the 4 depths just below the frontier (8 of the 24 training attempts
    #                      a cycle) and takes solve rates over the last 8 attempts, not 20: does keeping the picture of
    #                      what is mastered current stop the crash cycles? Its `reach` is measured with the shorter
    #                      window, so compare its deployed capability (a fixed budget, the same tasks), not its reach.
    "fresh": {"refresh": 8, "rate_window": 8},
    #   decay-100/-350     smooth recency: the policy is refit on ALL certified programs, each weighted by 0.5 ** (its age
    #                      in programs / half-life), half-life ~100 or ~350 programs (about 5 or 20 cycles). The hard
    #                      window of the recency lead drops the shallow programs; this only fades them.
    "decay-100": {"search_decay": 0.9931},
    "decay-350": {"search_decay": 0.998},
    "none": {"symbolic_mining": False, "search_learn": False, "search_wake_mult": 1},
}


def lead_config(arm: str = "reference", cycles: int = 20, preset: str = "kaggle"):
    """The open-ended configuration with every lead (as GPU runs use it), with one arm's switches applied."""
    from .presets import configure

    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}: one of {', '.join(ARMS)}")
    base = configure(preset, grammar="growing", all_leads=True, open_ended=True, cycles=cycles)
    return dataclasses.replace(base, **ARMS[arm])
