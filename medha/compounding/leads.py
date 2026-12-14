"""The four surviving leads as switches on the real loop's configuration (one place, shared by the CPU study
scripts/run/ablate_leads.py and the model-level study: expert.replay_record / scripts/run/run_compile.py --replay-arm).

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
    # added on 12 Dec for the diagnosis (scripts/run/diagnose_leads.py); every one exploratory:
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
    #   The plateau's suspected cause (12 Dec diagnosis): the search applies EVERY symbol at every node and never reads
    #   the task, so each macro makes every expansion dearer and the policy can only re-rank, never prune. Four arms test
    #   it as a 2 x 2 (reads the task? x tries only the best symbols?), plus a longer program horizon:
    #   conditioned        reads the task (conditioned.py: hindsight relabels + dreams), still tries every symbol
    #   topk               tries only the 12 cheapest symbols per node by the task-blind bigram prior, scoring charged
    #   cond-topk          both: the examples rank the symbols, only the best 12 (and any with no data) are applied
    #   cond-topk-deep     ... and programs of up to 6 symbols (the reference's cap is 4)
    "conditioned": {"conditioned_policy": True},
    "topk": {"search_topk": 12},
    "cond-topk": {"conditioned_policy": True, "search_topk": 12},
    "cond-topk-deep": {"conditioned_policy": True, "search_topk": 12, "search_depth": 6},
    #   With the expansion cost off the library's back, let the library grow by compression: admit what shortens held-out
    #   certified programs (mdl_admission) as well as what the validation search can use. mdl alone (every symbol still
    #   tried everywhere) was found to crowd the search; the pair asks whether pruning removes that cost.
    #   hier / cond-topk-hier   macros of macros (token-space mining, up to 32 steps). Inert at reach 6 (9 Dec); the
    #                           deployed horizon is set by how many steps the library packs into <= 4 symbols, and
    #                           flat mining almost never proposes a chunk past 12 steps (macro-24: 19 of 858 macros).
    "hier": {"hier_mining": True},
    "cond-topk-hier": {"conditioned_policy": True, "search_topk": 12, "hier_mining": True},
    "mdl": {"mdl_admission": True},
    "cond-topk-mdl": {"conditioned_policy": True, "search_topk": 12, "mdl_admission": True},
    #   The library holds at most 64 entries and, when full, drops the least used (oldest first), so a macro that has
    #   never been used is the first to go and one used once stays forever. The mdl arms fill it by cycle ~20 (30 of 40
    #   seeds of cond-topk-mdl reach 64, the reference never gets past 36), after which they churn. cond-topk-mdl-cap256
    #   asks whether that cap is what stops them: the same arm with room for 256.
    "cond-topk-mdl-cap256": {"conditioned_policy": True, "search_topk": 12, "mdl_admission": True,
                             "library_max": 256},
    #   SUPPLY (diagnostic, never candidates): cond-topk with 2x and 4x the training tasks a cycle, so about 2x and 4x the
    #   wake evaluations. The rung probe says the programs the loop solves show only the first 4-13 steps of a routine; if
    #   that is a shortage of solved programs, more of them should lift what the miners find. Not compute-matched on purpose.
    "cond-topk-tasks2": {"conditioned_policy": True, "search_topk": 12, "train_per_cycle": 48},
    "cond-topk-tasks4": {"conditioned_policy": True, "search_topk": 12, "train_per_cycle": 96},
    #   ...but the miner only ever sees the last `symbolic_window` (60) certified programs and the policy the last
    #   `search_window` (30), so extra solves push older ones out instead of adding to what is mined (first pilots of
    #   tasks4: no gain on seeds 0-1). win4 gives both four times the memory at the reference's supply (no extra
    #   evaluations); tasks4-win4 gives four times the supply AND four times the memory.
    "cond-topk-win4": {"conditioned_policy": True, "search_topk": 12, "symbolic_window": 240, "search_window": 120},
    "cond-topk-tasks4-win4": {"conditioned_policy": True, "search_topk": 12, "train_per_cycle": 96,
                              "symbolic_window": 240, "search_window": 120},
    #   (Erratum, 13 Dec: the reference's search_window is 0, every program, so the two arms above also SHORTEN the policy's memory
    #   from all programs to 120. The clean pair changes only what the miner sees:)
    "cond-topk-mwin4": {"conditioned_policy": True, "search_topk": 12, "symbolic_window": 240},
    "cond-topk-tasks4-mwin4": {"conditioned_policy": True, "search_topk": 12, "train_per_cycle": 96, "symbolic_window": 240},
    #   ORACLES (diagnostic, never candidates): cond-topk, with the library also handed the world's true routines read
    #   off the generator. How far would perfect discovery lift the best search we have? (A 13 Dec reading of the 40-cycle
    #   runs: the final library holds ~2 of the world's 83 routines and none of the newest 19, while a library of the true
    #   routines could write 96-99% of the test tasks in 4 symbols and the reference's writes 41%.)
    #   oracle6          the routines born in the last 6 cycles of growth (12 of them, ~91% of what tasks are drawn from),
    #                    dropped as they age out
    #   oracle-all       every routine of the world, the whole hierarchy (a new routine is a + b of older ones, so a prefix
    #                    of one is written through its ancestors); room for 256
    #   oracle-all-free  the same with ranking free (search_topk_fee 0): what the library would give if finding the right
    #                    macro cost nothing, separating knowledge from retrieval
    "cond-topk-oracle6": {"conditioned_policy": True, "search_topk": 12, "oracle_window": 6},
    "cond-topk-oracle-all": {"conditioned_policy": True, "search_topk": 12, "oracle_window": 1000, "library_max": 256},
    "cond-topk-oracle-all-free": {"conditioned_policy": True, "search_topk": 12, "oracle_window": 1000,
                                  "library_max": 256, "search_topk_fee": 0.0},
    #   PREFIX-CLOSED SEARCH (13 Dec). A task is cut at its depth, so nearly every task ends part-way through a routine, and the
    #   search had to spell that last piece out in primitives. Applying a macro runs its steps one after another anyway; this
    #   arm also compares each state on the way with the goal, at no evaluation, so the first j steps of any macro are
    #   candidates too. A bench of the search alone (perfect library, policy fit on teacher programs, 8 seeds) is where it
    #   came from; this is the same search in the loop with the system's own library.
    "cond-topk-prefix": {"conditioned_policy": True, "search_topk": 12, "search_prefix": True},
    #   ANCHORED MINING (13 Dec): the miner proposes chunks that start where a program starts (or a known macro ends) and stop
    #   where the continuations scatter, so they are aligned to the routines. Alone, and with the prefix-closed search it is
    #   built to feed (a bench of the miner alone: 300 true programs, 4 rounds, held-out tasks writable in <= 4 symbols:
    #   flat 0.79, anchored 0.63 with the plain search and 0.94 with the prefix-closed one).
    "cond-topk-anchored": {"conditioned_policy": True, "search_topk": 12, "anchored_mining": True},
    "cond-topk-prefix-anchored": {"conditioned_policy": True, "search_topk": 12, "search_prefix": True,
                                  "anchored_mining": True},
    #   COMPOSITION MINING (13 Dec): the world grows by composition, so what the system cannot write yet is often a + b of two
    #   macros it has. Candidates a + b (a among the 6 newest macros) are tried on the training tasks the search failed on,
    #   prefix-closed, charged to the arm's evaluations, and go through the same admission as mined chunks.
    "cond-topk-compose": {"conditioned_policy": True, "search_topk": 12, "compose_mining": True},
    "cond-topk-prefix-compose": {"conditioned_policy": True, "search_topk": 12, "search_prefix": True,
                                 "compose_mining": True},
    #   NORMAL FORM (13 Dec): the search returns the first program it meets, one of the orderings that compute the same
    #   function; mining over programs rewritten to the table's canonical form stops one routine's support from being split
    "cond-topk-norm": {"conditioned_policy": True, "search_topk": 12, "normalize_programs": True},
    "cond-topk-prefix-norm": {"conditioned_policy": True, "search_topk": 12, "search_prefix": True,
                              "normalize_programs": True},
    "cond-topk-prefix-anchored-norm": {"conditioned_policy": True, "search_topk": 12, "search_prefix": True,
                                       "anchored_mining": True, "normalize_programs": True},
    #   HIERARCHICAL MINING UNDER THE PREFIX-CLOSED SEARCH (13 Dec): the world composes whole routines (a new one is a + b of
    #   older ones) and a task is cut part-way through the last, so a certified program ends in `b~j`. Token-space mining
    #   (the old hier arms, "inert at reach 6") counted (a, b~5) and (a, b~7) as different pairs; here they are one pair
    #   and the chunk it proposes is a + b whole.
    "cond-topk-prefix-hier": {"conditioned_policy": True, "search_topk": 12, "search_prefix": True, "hier_mining": True},
    "cond-topk-prefix-norm-hier": {"conditioned_policy": True, "search_topk": 12, "search_prefix": True,
                                   "hier_mining": True, "normalize_programs": True},
    #   WORLD-FEATURE CONTROL (13 Dec): the generator's tasks are accepted only if irreducible (no program of fewer steps
    #   computes them, up to the depth table's cap), and that filter selects draws that begin with two or three RANDOM
    #   primitives, which no routine macro can anchor on. These arms switch the filter off (everything else unchanged) to ask
    #   how much of the discovery gap belongs to that feature of the world and how much to the loop.
    "cond-topk-reducible": {"conditioned_policy": True, "search_topk": 12, "irreducible": False},
    "cond-topk-prefix-reducible": {"conditioned_policy": True, "search_topk": 12, "search_prefix": True, "irreducible": False},
    "cond-topk-prefix-hier-reducible": {"conditioned_policy": True, "search_topk": 12, "search_prefix": True,
                                        "hier_mining": True, "irreducible": False},
    "cond-topk-prefix-oracle-propose-reducible": {"conditioned_policy": True, "search_topk": 12, "search_prefix": True,
                                                  "oracle_propose": 6, "irreducible": False},
    #   ... and only the pairs that stick together (lift >= 2 against the chance of two routines standing next to each other):
    #   tasks are concatenations of routine draws, so adjacent routines are frequent pairs that are not routines
    "cond-topk-prefix-hier-assoc": {"conditioned_policy": True, "search_topk": 12, "search_prefix": True,
                                    "hier_mining": True, "hier_assoc": 2.0},
    #   LADDER SPEED (13 Dec): the anchored arm's libraries hold prefixes of routines up to 13 steps at cycle 40, the frontier is
    #   at 14-20 and the whole routines are 21-24; more candidates and a longer memory per sleep
    "cond-topk-prefix-anchored-norm-k16": {"conditioned_policy": True, "search_topk": 12, "search_prefix": True,
                                           "anchored_mining": True, "normalize_programs": True, "mine_k": 16},
    "cond-topk-prefix-anchored-norm-w120": {"conditioned_policy": True, "search_topk": 12, "search_prefix": True,
                                            "anchored_mining": True, "normalize_programs": True, "mine_k": 16,
                                            "symbolic_window": 120},
    #   the ceiling of any MINER (diagnostic): every routine of the last 6 cycles is put to the loop's own admission each
    #   sleep, uncharged; nothing is added without passing the gate
    "cond-topk-prefix-oracle-propose": {"conditioned_policy": True, "search_topk": 12, "search_prefix": True,
                                        "oracle_propose": 6},
    #   the ceiling of that direction: prefix-closed search with the perfect library (diagnostic, like the oracles above)
    "cond-topk-prefix-oracle-all": {"conditioned_policy": True, "search_topk": 12, "search_prefix": True,
                                    "oracle_window": 1000, "library_max": 256},
    "none": {"symbolic_mining": False, "search_learn": False, "search_wake_mult": 1},
    #   THE WHOLE-ROUTINE WORLD (13 Dec; research/UNBOUNDED.md). Every task is a concatenation of COMPLETE routines, never one
    #   cut part-way (dsl.TaskGenerator(whole=True)); everything else about the world is as before. It is the positive control
    #   of the cost-per-level test: if the loop's price per level stays flat even here, the cut world's rising price is what
    #   hiding most of every routine costs; if it rises here too, the limit is in the loop's own machinery.
    #   whole-cond-topk(-g1/-g4)   the confirmed lever, in a world that adds 2 (1, 4) routines a cycle
    #   whole-cond-topk-nk         ... with no library (the compute-matched control: same search, same policy, no macros)
    #   whole-cond-topk-prefix     ... with prefix-closed search;  whole-cond-topk-hier  ... with macros of macros
    "whole-cond-topk": {"conditioned_policy": True, "search_topk": 12, "world_whole": True},
    "whole-cond-topk-g1": {"conditioned_policy": True, "search_topk": 12, "world_whole": True, "world_grow": 1},
    "whole-cond-topk-g4": {"conditioned_policy": True, "search_topk": 12, "world_whole": True, "world_grow": 4},
    "whole-cond-topk-nk": {"conditioned_policy": True, "search_topk": 12, "world_whole": True,
                           "symbolic_mining": False},
    "whole-cond-topk-prefix": {"conditioned_policy": True, "search_topk": 12, "search_prefix": True,
                               "world_whole": True},
    "whole-cond-topk-hier": {"conditioned_policy": True, "search_topk": 12, "hier_mining": True, "world_whole": True},
    #   (the default width is 1, so the `w1` arms do not name it: an arm that restates a default would change nothing)
    #   THE LADDER (13 Dec; research/UNBOUNDED.md): `w` fixed hidden programs of 96 steps, a task being the first `depth` steps of
    #   one of them (dsl grammar="ladder"). Nothing grows; each depth is the last plus one step. The positive control of the
    #   price-per-level test, with its width the one thing that varies: depth is unbounded within the run, the number of
    #   distinct structures to master is `w`. `-nk` is the compute-matched control with no library. `iid-cond-topk` is the
    #   negative control: every task a fresh random program, no structure to reuse, so no loop can compound. `-prefix` and
    #   `-hier` (exploratory, no registered prediction for `-hier`) ask whether prefix-closed search or macros of macros
    #   lift the wall that 4 symbols x 12 steps puts at about depth 48.
    "ladder-w1": {"conditioned_policy": True, "search_topk": 12, "grammar": "ladder", "max_depth": 96},
    "ladder-w2": {"conditioned_policy": True, "search_topk": 12, "grammar": "ladder", "ladder_width": 2, "max_depth": 96},
    "ladder-w4": {"conditioned_policy": True, "search_topk": 12, "grammar": "ladder", "ladder_width": 4, "max_depth": 96},
    "ladder-w8": {"conditioned_policy": True, "search_topk": 12, "grammar": "ladder", "ladder_width": 8, "max_depth": 96},
    "ladder-w1-nk": {"conditioned_policy": True, "search_topk": 12, "grammar": "ladder",
                     "max_depth": 96, "symbolic_mining": False},
    "ladder-w4-nk": {"conditioned_policy": True, "search_topk": 12, "grammar": "ladder", "ladder_width": 4,
                     "max_depth": 96, "symbolic_mining": False},
    "ladder-w1-prefix": {"conditioned_policy": True, "search_topk": 12, "search_prefix": True, "grammar": "ladder",
                         "max_depth": 96},
    "ladder-w1-hier": {"conditioned_policy": True, "search_topk": 12, "hier_mining": True, "grammar": "ladder",
                       "max_depth": 96},
    # What lifted the wall (13 Dec, after the first ladder runs stalled at depth 17-23 with flat macros of at most 12 steps and
    # 4 symbols to a program; research/UNBOUNDED.md section 10). In the version-1 world, 3 seeds: macros of macros reached 30,
    # 36 and 35 at a flat price; prefix-closed search alone stopped at 23, 17 and 18, and added nothing on top of the hierarchy
    # (26, 36, 18). In version 2 every depth is a real step, so a macro that reaches depth 32 has about 32 steps and the 32-step
    # cap of the hierarchy binds just where the runs get to: `-long` lifts it to 128. `cap24` is the plain loop with its flat
    # macros allowed 24 steps (does the wall move with the cap?). The `-hier` width arms ask what a wider ladder costs once the
    # wall is gone.
    "ladder-w1-hier-prefix": {"conditioned_policy": True, "search_topk": 12, "hier_mining": True, "search_prefix": True,
                              "grammar": "ladder", "max_depth": 96},
    "ladder-w1-hier-long": {"conditioned_policy": True, "search_topk": 12, "hier_mining": True, "hier_max_steps": 128,
                            "grammar": "ladder", "max_depth": 96},
    "ladder-w1-cap24": {"conditioned_policy": True, "search_topk": 12, "macro_max_len": 24, "grammar": "ladder",
                        "max_depth": 96},
    "ladder-w2-hier": {"conditioned_policy": True, "search_topk": 12, "hier_mining": True, "grammar": "ladder",
                       "ladder_width": 2, "max_depth": 96},
    "ladder-w4-hier": {"conditioned_policy": True, "search_topk": 12, "hier_mining": True, "grammar": "ladder",
                       "ladder_width": 4, "max_depth": 96},
    "ladder-w8-hier": {"conditioned_policy": True, "search_topk": 12, "hier_mining": True, "grammar": "ladder",
                       "ladder_width": 8, "max_depth": 96},
    # RETIREMENT (13 Dec; research/UNBOUNDED.md sections 13 and 14). The 160-cycle run of `ladder-w1-hier-long` climbed at a constant
    # price to depth 51 and then stalled for 30 cycles, with 27 macros of which 25 had not been used for 20 cycles: the search
    # tries the whole hierarchy and the evaluations a frontier task needs grow with its square (35 with the newest macro alone,
    # over 2,400 with all). `retire_after` N drops a macro no certified training program has used for N cycles. Every arm audits
    # what the library still solves (`audit_every`), because retiring costs the shallow depths nobody trains any more.
    # `ladder-w1-retire` (no macros of macros) asks whether retiring alone lifts the 12-step wall: it should not.
    "ladder-w1-hier-retire": {"conditioned_policy": True, "search_topk": 12, "hier_mining": True, "hier_max_steps": 128,
                              "grammar": "ladder", "max_depth": 96, "retire_after": 8, "audit_every": 10},
    "ladder-w1-hier-retire4": {"conditioned_policy": True, "search_topk": 12, "hier_mining": True, "hier_max_steps": 128,
                               "grammar": "ladder", "max_depth": 96, "retire_after": 4, "audit_every": 10},
    "ladder-w1-hier-retire16": {"conditioned_policy": True, "search_topk": 12, "hier_mining": True, "hier_max_steps": 128,
                                "grammar": "ladder", "max_depth": 96, "retire_after": 16, "audit_every": 10},
    "ladder-w1-retire": {"conditioned_policy": True, "search_topk": 12, "grammar": "ladder", "max_depth": 96,
                         "retire_after": 8, "audit_every": 10},
    "ladder-w4-hier-retire": {"conditioned_policy": True, "search_topk": 12, "hier_mining": True, "hier_max_steps": 128,
                              "grammar": "ladder", "ladder_width": 4, "max_depth": 96, "retire_after": 8, "audit_every": 10},
    "iid-hier-retire": {"conditioned_policy": True, "search_topk": 12, "hier_mining": True, "grammar": "iid", "max_depth": 96,
                        "retire_after": 8, "audit_every": 10},
    # the controls that audit but never retire (the `-hier-long` and `-w4-hier` arms above, with the audit on, and no library)
    "ladder-w1-hier-audit": {"conditioned_policy": True, "search_topk": 12, "hier_mining": True, "hier_max_steps": 128,
                             "grammar": "ladder", "max_depth": 96, "audit_every": 10},
    "ladder-w4-hier-audit": {"conditioned_policy": True, "search_topk": 12, "hier_mining": True, "hier_max_steps": 128,
                             "grammar": "ladder", "ladder_width": 4, "max_depth": 96, "audit_every": 10},
    "ladder-w1-nk-audit": {"conditioned_policy": True, "search_topk": 12, "grammar": "ladder", "max_depth": 96,
                           "symbolic_mining": False, "audit_every": 10},
    # FINISHING A ROUTINE WITH ONE STEP (13 Dec; exploratory, not part of confirm3). Retirement keeps the price flat by forgetting the
    # lower rungs (retention 0.12 at the end, section 13). `search_finish` is the other way to pay less for a big library: the child of a
    # macro is also tried against every primitive (charged), so a task one step past a routine costs about 7 n evaluations, not n squared.
    "ladder-w1-hier-finish": {"conditioned_policy": True, "search_topk": 12, "hier_mining": True, "hier_max_steps": 128,
                              "grammar": "ladder", "max_depth": 96, "search_finish": True, "audit_every": 10},
    # the first finishing runs (two seeds, 160 cycles) kept every level (the audit solved all of it) and stalled at depth 68 to 71 with
    # exactly 64 macros: the library's own cap (`library_max`), which evicts the least used. These two lift it; the second also scans newest first.
    "ladder-w1-hier-finish256": {"conditioned_policy": True, "search_topk": 12, "hier_mining": True, "hier_max_steps": 128,
                                 "grammar": "ladder", "max_depth": 96, "search_finish": True, "library_max": 256,
                                 "audit_every": 10},
    "ladder-w1-hier-finish-new": {"conditioned_policy": True, "search_topk": 12, "hier_mining": True, "hier_max_steps": 128,
                                  "grammar": "ladder", "max_depth": 96, "search_finish": True, "search_newest_first": True,
                                  "library_max": 256, "audit_every": 10},
    "ladder-w1-hier-finish-retire": {"conditioned_policy": True, "search_topk": 12, "hier_mining": True, "hier_max_steps": 128,
                                     "grammar": "ladder", "max_depth": 96, "search_finish": True, "retire_after": 8,
                                     "audit_every": 10},
    # the arms that only `confirm4` adds (research/UNBOUNDED.md section 16): the finishing arm's matched control (the same library cap of 256,
    # no finishing step, no newest-first order), the negative control with the finishing step on, and four lineages with it on
    "ladder-w1-hier-audit256": {"conditioned_policy": True, "search_topk": 12, "hier_mining": True, "hier_max_steps": 128,
                                "grammar": "ladder", "max_depth": 96, "library_max": 256, "audit_every": 10},
    "ladder-w4-hier-audit256": {"conditioned_policy": True, "search_topk": 12, "hier_mining": True, "hier_max_steps": 128,
                                "grammar": "ladder", "ladder_width": 4, "max_depth": 96, "library_max": 256, "audit_every": 10},
    "iid-hier-finish-new": {"conditioned_policy": True, "search_topk": 12, "hier_mining": True, "hier_max_steps": 128,
                            "grammar": "iid", "max_depth": 96, "search_finish": True, "search_newest_first": True,
                            "library_max": 256, "audit_every": 10},
    "ladder-w4-hier-finish-new": {"conditioned_policy": True, "search_topk": 12, "hier_mining": True, "hier_max_steps": 128,
                                  "grammar": "ladder", "ladder_width": 4, "max_depth": 96, "search_finish": True,
                                  "search_newest_first": True, "library_max": 256, "audit_every": 10},
    # a longer world (exploratory): 160 steps, and macros long enough to span it
    "ladder160-w1-hier-retire": {"conditioned_policy": True, "search_topk": 12, "hier_mining": True, "hier_max_steps": 320,
                                 "grammar": "ladder", "ladder_len": 160, "max_depth": 160, "retire_after": 8,
                                 "audit_every": 10},
    "ladder160-w1-hier-finish-new": {"conditioned_policy": True, "search_topk": 12, "hier_mining": True, "hier_max_steps": 320,
                                     "grammar": "ladder", "ladder_len": 160, "max_depth": 160, "search_finish": True,
                                     "search_newest_first": True, "library_max": 256, "audit_every": 10},
    # ROUTINES WITH PARAMETERS (14 Dec; research/UNBOUNDED.md section 20). Templates (constants as holes, mined by anti-unification,
    # admitted by the same search test) added to the confirm4 finishing arm, in the worlds where the oracle says they can and cannot
    # matter: 8 and 4 lineages (20% / 3% of 8-step windows recur in another lineage up to constants, 0.3% / 0% exactly), one lineage
    # (nothing to share: the no-harm check), the growing world (94% recurs exactly: nothing for templates) and the iid control.
    "ladder-w8-hier-finish-new": {"conditioned_policy": True, "search_topk": 12, "hier_mining": True, "hier_max_steps": 128,
                                  "grammar": "ladder", "ladder_width": 8, "max_depth": 96, "search_finish": True,
                                  "search_newest_first": True, "library_max": 256, "audit_every": 10},
    **{f"{arm}-tpl": {**cfg, "templates": True} for arm, cfg in {
        "ladder-w8-hier-finish-new": {"conditioned_policy": True, "search_topk": 12, "hier_mining": True,
                                      "hier_max_steps": 128, "grammar": "ladder", "ladder_width": 8, "max_depth": 96,
                                      "search_finish": True, "search_newest_first": True, "library_max": 256,
                                      "audit_every": 10},
        "ladder-w4-hier-finish-new": {"conditioned_policy": True, "search_topk": 12, "hier_mining": True,
                                      "hier_max_steps": 128, "grammar": "ladder", "ladder_width": 4, "max_depth": 96,
                                      "search_finish": True, "search_newest_first": True, "library_max": 256,
                                      "audit_every": 10},
        "ladder-w1-hier-finish-new": {"conditioned_policy": True, "search_topk": 12, "hier_mining": True,
                                      "hier_max_steps": 128, "grammar": "ladder", "max_depth": 96, "search_finish": True,
                                      "search_newest_first": True, "library_max": 256, "audit_every": 10},
        "iid-hier-finish-new": {"conditioned_policy": True, "search_topk": 12, "hier_mining": True, "hier_max_steps": 128,
                                "grammar": "iid", "max_depth": 96, "search_finish": True, "search_newest_first": True,
                                "library_max": 256, "audit_every": 10},
        "cond-topk": {"conditioned_policy": True, "search_topk": 12},
    }.items()},
    "iid-cond-topk": {"conditioned_policy": True, "search_topk": 12, "grammar": "iid", "max_depth": 96},
    # the negative control with the whole mechanism on: macros of macros in a world with no structure to reuse
    "iid-hier": {"conditioned_policy": True, "search_topk": 12, "hier_mining": True, "grammar": "iid", "max_depth": 96},
}


def lead_config(arm: str = "reference", cycles: int = 20, preset: str = "kaggle"):
    """The open-ended configuration with every lead (as GPU runs use it), with one arm's switches applied."""
    from .presets import configure

    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}: one of {', '.join(ARMS)}")
    base = configure(preset, grammar="growing", all_leads=True, open_ended=True, cycles=cycles)
    return dataclasses.replace(base, **ARMS[arm])
