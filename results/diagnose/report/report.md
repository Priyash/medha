# What limits each lead (exploratory; paired by seed)

Instrumenting changes nothing: the reach series equals the earlier study's for the same seed in .

## The wall: how far reach climbs, when it breaks, and whether the system is left with nothing to learn from (zero_cycles: cycles solving at most 1 of 24 training tasks; terminal: the last 5 were all like that; admitted: macros admitted in the whole run / after cycle 20)

| arm | n | late_reach | peak | peak_cycle | broke | break_cycle | drop | zero_cycles | terminal | solved_late | admitted | admitted_late | library_final |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

## Deployed capability at the last snapshot (fixed budget; the world as it then is). cover: share of tasks the library writes in <= 4 symbols; efficiency: pass among those; cap_big: pass at 4x the budget; retention_20: the last system on the world of cycle 20 minus the cycle-20 system on it; reach_gap: training reach minus deployed reach

| arm | n | late_sealed | cap | cap_shallow | cap_deep | train_reach | deployed_reach | reach_gap | cover | efficiency | cap_big | retention_20 | evals_wake | evals_eval | macros | macro_len | macro_mass_at_start | macro_token_share_fit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

## Paired by seed (first arm minus second)

| comparison | metric | n | mean difference | 95% CI | p (sign-flip) | wins/losses |
| --- | --- | --- | --- | --- | --- | --- |
