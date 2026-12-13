# What limits each lead (exploratory; paired by seed)

Instrumenting changes nothing: the reach series equals the earlier study's for the same seed in recency 40/40, amp-2x-budget 40/40, amp-matched-budget 40/40, no-knowledge 40/40, no-policy 40/40, reference 40/40, no-amplification 40/40.

## The wall: how far reach climbs, when it breaks, and whether the system is left with nothing to learn from (zero_cycles: cycles solving at most 1 of 24 training tasks; terminal: the last 5 were all like that; admitted: macros admitted in the whole run / after cycle 20)

| arm | n | late_reach | peak | peak_cycle | broke | break_cycle | drop | zero_cycles | terminal | solved_late | admitted | admitted_late | library_final |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reference | 80 | 7.97 | 10.45 | 26.69 | 0.93 | 20.76 | 2.23 | 0.91 | 0.01 | 12.45 | 21.23 | 8.88 | 21.23 |
| no-knowledge | 40 | 3.77 | 4.00 | 8.97 | 0.38 | 23.93 | 0.30 | 0.03 | 0.00 | 11.16 | 0.00 | 0.00 | 0.00 |
| no-policy | 40 | 6.35 | 8.65 | 25.48 | 0.80 | 23.56 | 2.30 | 0.78 | 0.00 | 11.94 | 18.40 | 7.47 | 18.40 |
| no-amplification | 40 | 6.49 | 8.95 | 24.20 | 0.90 | 20.69 | 2.42 | 0.72 | 0.00 | 12.57 | 18.93 | 7.33 | 18.93 |
| amp-matched-budget | 40 | 7.95 | 10.45 | 26.62 | 0.88 | 19.94 | 2.35 | 0.97 | 0.00 | 12.45 | 20.27 | 8.18 | 20.27 |
| amp-2x-budget | 40 | 8.72 | 11.20 | 27.38 | 0.88 | 20.14 | 2.15 | 1.00 | 0.03 | 12.88 | 20.60 | 8.78 | 20.60 |
| recency | 40 | 7.80 | 11.15 | 24.57 | 0.95 | 21.21 | 3.23 | 1.95 | 0.03 | 11.68 | 19.35 | 7.53 | 19.35 |
| recency-100 | 40 | 7.45 | 10.75 | 24.15 | 0.95 | 20.53 | 3.12 | 1.43 | 0.00 | 12.28 | 19.00 | 6.80 | 19.00 |
| recency-300 | 40 | 8.80 | 11.62 | 26.12 | 0.93 | 21.22 | 2.70 | 1.15 | 0.00 | 12.08 | 20.82 | 8.25 | 20.82 |
| macro-24 | 40 | 9.16 | 11.75 | 26.32 | 0.93 | 21.38 | 2.30 | 1.05 | 0.03 | 12.24 | 21.45 | 8.90 | 21.45 |
| mine-32 | 40 | 9.35 | 11.88 | 26.23 | 0.90 | 22.53 | 2.25 | 0.88 | 0.00 | 12.17 | 26.27 | 12.03 | 26.27 |
| world-slow | 40 | 9.25 | 12.28 | 25.82 | 0.85 | 21.53 | 2.98 | 1.35 | 0.03 | 11.90 | 19.88 | 6.90 | 19.88 |
| fresh | 40 | 7.53 | 11.00 | 28.57 | 0.97 | 16.33 | 3.33 | 0.00 | 0.00 | 15.99 | 20.32 | 9.03 | 20.32 |
| decay-100 | 40 | 8.92 | 11.55 | 25.80 | 0.93 | 20.95 | 2.23 | 1.18 | 0.00 | 12.76 | 21.48 | 8.30 | 21.48 |
| decay-350 | 40 | 9.07 | 11.68 | 26.12 | 0.93 | 21.78 | 2.50 | 1.25 | 0.03 | 12.28 | 21.15 | 8.38 | 21.15 |
| conditioned | 40 | 7.95 | 10.60 | 26.00 | 0.82 | 23.21 | 2.73 | 0.90 | 0.00 | 12.02 | 19.35 | 7.30 | 19.35 |
| topk | 40 | 2.58 | 3.95 | 14.53 | 0.42 | 22.65 | 1.38 | 0.33 | 0.00 | 12.03 | 10.47 | 4.62 | 10.47 |
| cond-topk | 80 | 9.46 | 12.24 | 27.52 | 0.89 | 21.41 | 2.66 | 0.89 | 0.01 | 12.76 | 20.31 | 7.88 | 20.31 |
| cond-topk-deep | 39 | 9.46 | 11.97 | 26.44 | 0.92 | 20.97 | 2.23 | 0.69 | 0.00 | 12.63 | 19.36 | 8.21 | 19.36 |
| mdl | 40 | 7.93 | 10.90 | 25.45 | 0.88 | 20.51 | 2.60 | 1.05 | 0.00 | 12.18 | 92.28 | 49.50 | 60.05 |
| cond-topk-mdl | 40 | 9.07 | 12.03 | 26.32 | 0.93 | 20.35 | 2.85 | 0.78 | 0.00 | 12.67 | 114.22 | 64.85 | 61.38 |
| hier | 40 | 9.44 | 11.95 | 26.52 | 0.88 | 21.03 | 2.40 | 0.95 | 0.00 | 12.11 | 23.68 | 10.43 | 23.68 |
| cond-topk-hier | 40 | 10.23 | 13.20 | 27.65 | 0.88 | 22.26 | 2.90 | 0.80 | 0.00 | 12.03 | 23.95 | 10.28 | 23.95 |
| cond-topk-oracle-all | 40 | 11.06 | 13.12 | 26.98 | 0.75 | 23.00 | 1.77 | 0.12 | 0.00 | 13.36 | 11.97 | 4.58 | 95.00 |
| cond-topk-oracle-all-free | 40 | 11.73 | 13.88 | 27.93 | 0.88 | 22.97 | 1.82 | 0.12 | 0.00 | 13.20 | 11.03 | 4.20 | 94.08 |
| cond-topk-oracle6 | 40 | 11.00 | 13.32 | 31.20 | 0.82 | 23.45 | 1.90 | 0.38 | 0.00 | 14.02 | 17.93 | 6.70 | 29.82 |
| cond-topk-prefix | 40 | 9.82 | 12.85 | 29.12 | 0.88 | 19.49 | 2.77 | 1.12 | 0.00 | 12.15 | 17.43 | 6.83 | 17.43 |
| cond-topk-prefix-anchored-norm | 40 | 10.65 | 13.47 | 29.02 | 0.88 | 22.20 | 2.45 | 0.88 | 0.00 | 12.29 | 20.45 | 8.78 | 20.45 |
| cond-topk-prefix-hier | 40 | 10.14 | 13.35 | 28.88 | 0.88 | 20.29 | 3.02 | 1.20 | 0.00 | 11.69 | 20.48 | 8.85 | 20.48 |
| cond-topk-prefix-norm | 40 | 10.48 | 12.97 | 27.62 | 0.85 | 21.59 | 2.05 | 0.93 | 0.00 | 12.64 | 17.75 | 7.00 | 17.75 |
| cond-topk-prefix-norm-hier | 40 | 9.96 | 12.93 | 27.10 | 0.85 | 22.38 | 2.67 | 0.78 | 0.00 | 12.06 | 21.12 | 8.93 | 21.12 |
| cond-topk-prefix-oracle-all | 32 | 14.57 | 16.03 | 25.75 | 0.81 | 21.65 | 1.22 | 0.09 | 0.00 | 13.54 | 6.06 | 2.03 | 88.56 |
| cond-topk-prefix-oracle-propose | 32 | 16.66 | 18.22 | 35.94 | 0.88 | 23.89 | 0.78 | 0.12 | 0.00 | 15.22 | 27.75 | 13.84 | 27.75 |

## Deployed capability at the last snapshot (fixed budget; the world as it then is). cover: share of tasks the library writes in <= 4 symbols; efficiency: pass among those; cap_big: pass at 4x the budget; retention_20: the last system on the world of cycle 20 minus the cycle-20 system on it; reach_gap: training reach minus deployed reach

| arm | n | late_sealed | cap | cap_shallow | cap_deep | train_reach | deployed_reach | reach_gap | cover | efficiency | cap_big | retention_20 | evals_wake | evals_eval | macros | macro_len | macro_mass_at_start | macro_token_share_fit |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reference | 80 | 0.67 | 0.37 | 0.57 | 0.20 | 8.22 | 4.90 | 3.33 | 0.41 | 0.63 | 0.46 | 0.05 | 535,478 | 214,571 | 21.23 | 5.39 | 0.56 | 0.50 |
| no-knowledge | 40 | 0.60 | 0.19 | 0.42 | 0.00 | 3.70 | 3.60 | 0.10 | 0.23 | 0.84 | 0.20 | 0.00 | 583,697 | 250,153 | 0.00 |  | 0.00 | 0.00 |
| no-policy | 40 | 0.59 | 0.28 | 0.50 | 0.10 | 6.35 | 3.80 | 2.55 | 0.37 | 0.58 | 0.43 | 0.04 | 600,880 | 253,144 | 18.40 | 4.93 | 0.44 | 0.55 |
| no-amplification | 40 | 0.67 | 0.38 | 0.62 | 0.19 | 6.53 | 5.45 | 1.07 | 0.42 | 0.66 | 0.46 | 0.04 | 282,450 | 205,203 | 18.93 | 4.96 | 0.64 | 0.54 |
| amp-matched-budget | 40 | 0.72 | 0.40 | 0.61 | 0.22 | 8.10 | 5.45 | 2.65 | 0.42 | 0.67 | 0.49 | 0.04 | 428,912 | 300,884 | 20.27 | 5.27 | 0.60 | 0.52 |
| amp-2x-budget | 40 | 0.75 | 0.40 | 0.60 | 0.23 | 9.05 | 4.90 | 4.15 | 0.42 | 0.67 | 0.49 | 0.03 | 527,537 | 361,482 | 20.60 | 5.53 | 0.57 | 0.51 |
| recency | 40 | 0.53 | 0.34 | 0.50 | 0.22 | 7.92 | 3.35 | 4.58 | 0.40 | 0.56 | 0.45 | 0.06 | 548,534 | 242,559 | 19.35 | 5.55 | 0.61 | 0.71 |
| recency-100 | 40 | 0.57 | 0.38 | 0.55 | 0.24 | 7.62 | 3.50 | 4.12 | 0.43 | 0.59 | 0.47 | 0.07 | 525,504 | 227,583 | 19.00 | 5.25 | 0.78 | 0.74 |
| recency-300 | 40 | 0.58 | 0.38 | 0.54 | 0.25 | 8.93 | 2.95 | 5.97 | 0.42 | 0.59 | 0.46 | 0.04 | 526,277 | 221,170 | 20.82 | 5.53 | 0.75 | 0.69 |
| macro-24 | 40 | 0.67 | 0.41 | 0.60 | 0.26 | 9.45 | 5.30 | 4.15 | 0.42 | 0.66 | 0.50 | 0.05 | 531,718 | 214,738 | 21.45 | 5.76 | 0.58 | 0.51 |
| mine-32 | 40 | 0.66 | 0.43 | 0.61 | 0.28 | 9.62 | 5.25 | 4.38 | 0.44 | 0.66 | 0.50 | 0.06 | 522,457 | 212,990 | 26.27 | 5.89 | 0.60 | 0.53 |
| world-slow | 40 | 0.71 | 0.39 | 0.60 | 0.21 | 9.30 | 5.40 | 3.90 | 0.42 | 0.67 | 0.46 | 0.07 | 522,482 | 208,546 | 19.88 | 5.28 | 0.59 | 0.53 |
| fresh | 40 | 0.76 | 0.43 | 0.67 | 0.22 | 7.67 | 6.55 | 1.12 | 0.45 | 0.70 | 0.53 | 0.06 | 397,902 | 199,176 | 20.32 | 5.07 | 0.51 | 0.46 |
| decay-100 | 40 | 0.64 | 0.41 | 0.57 | 0.27 | 9.32 | 4.25 | 5.08 | 0.43 | 0.62 | 0.51 | 0.04 | 524,905 | 219,204 | 21.48 | 5.47 | 0.71 | 0.51 |
| decay-350 | 40 | 0.67 | 0.42 | 0.61 | 0.26 | 9.18 | 5.20 | 3.98 | 0.41 | 0.67 | 0.51 | 0.06 | 529,349 | 216,180 | 21.15 | 5.56 | 0.62 | 0.50 |
| conditioned | 40 | 0.73 | 0.43 | 0.65 | 0.25 | 7.88 | 5.75 | 2.12 | 0.38 | 0.70 | 0.48 | 0.06 | 506,629 | 180,480 | 19.35 | 5.35 | 0.61 | 0.48 |
| topk | 40 | 0.35 | 0.12 | 0.27 | 0.00 | 2.58 | 2.15 | 0.42 | 0.34 | 0.34 | 0.14 | 0.01 | 537,830 | 278,969 | 10.47 | 3.00 | 0.47 | 0.39 |
| cond-topk | 80 | 0.74 | 0.46 | 0.64 | 0.30 | 9.57 | 5.55 | 4.03 | 0.37 | 0.72 | 0.51 | 0.05 | 469,569 | 160,221 | 20.31 | 5.48 | 0.55 | 0.47 |
| cond-topk-deep | 39 | 0.75 | 0.47 | 0.66 | 0.32 | 9.74 | 5.95 | 3.79 | 0.38 | 0.72 | 0.53 | 0.07 | 464,941 | 161,069 | 19.36 | 5.55 | 0.57 | 0.42 |
| mdl | 40 | 0.68 | 0.41 | 0.62 | 0.23 | 8.30 | 5.80 | 2.50 | 0.48 | 0.65 | 0.51 | 0.07 | 547,114 | 208,193 | 60.05 | 4.85 | 0.62 | 0.56 |
| cond-topk-mdl | 40 | 0.74 | 0.49 | 0.67 | 0.34 | 9.18 | 6.30 | 2.88 | 0.44 | 0.69 | 0.55 | 0.05 | 489,896 | 171,209 | 61.38 | 5.09 | 0.66 | 0.56 |
| hier | 40 | 0.67 | 0.41 | 0.59 | 0.26 | 9.55 | 4.55 | 5.00 | 0.43 | 0.65 | 0.50 | 0.05 | 525,852 | 213,338 | 23.68 | 6.11 | 0.59 | 0.52 |
| cond-topk-hier | 40 | 0.74 | 0.48 | 0.66 | 0.33 | 10.30 | 6.25 | 4.05 | 0.38 | 0.72 | 0.54 | 0.03 | 466,051 | 160,060 | 23.95 | 6.39 | 0.59 | 0.49 |
| cond-topk-oracle-all | 40 | 0.68 | 0.56 | 0.61 | 0.52 | 11.35 | 4.35 | 7.00 | 0.96 | 0.58 | 0.63 | 0.00 | 449,550 | 162,246 | 95.00 | 15.76 | 0.82 | 0.72 |
| cond-topk-oracle-all-free | 40 | 0.68 | 0.57 | 0.61 | 0.53 | 12.05 | 4.50 | 7.55 | 0.96 | 0.59 | 0.64 | -0.03 | 441,795 | 158,068 | 94.08 | 15.85 | 0.81 | 0.71 |
| cond-topk-oracle6 | 40 | 0.66 | 0.53 | 0.61 | 0.45 | 11.43 | 5.30 | 6.12 | 0.62 | 0.65 | 0.58 | -0.04 | 443,060 | 168,230 | 29.82 | 11.59 | 0.60 | 0.61 |
| cond-topk-prefix | 40 | 0.76 | 0.50 | 0.69 | 0.35 | 10.07 | 6.75 | 3.33 | 0.37 | 0.77 | 0.57 | 0.05 | 454,988 | 148,956 | 17.43 | 5.75 | 0.55 | 0.48 |
| cond-topk-prefix-anchored-norm | 40 | 0.76 | 0.49 | 0.67 | 0.33 | 11.03 | 6.70 | 4.33 | 0.32 | 0.76 | 0.55 | 0.08 | 450,555 | 147,397 | 20.45 | 6.51 | 0.61 | 0.51 |
| cond-topk-prefix-hier | 40 | 0.77 | 0.52 | 0.70 | 0.37 | 10.32 | 6.80 | 3.52 | 0.36 | 0.78 | 0.57 | 0.06 | 457,542 | 147,987 | 20.48 | 6.93 | 0.57 | 0.49 |
| cond-topk-prefix-norm | 40 | 0.76 | 0.54 | 0.69 | 0.41 | 10.93 | 7.45 | 3.48 | 0.33 | 0.78 | 0.59 | 0.07 | 451,770 | 150,475 | 17.75 | 5.63 | 0.56 | 0.48 |
| cond-topk-prefix-norm-hier | 40 | 0.77 | 0.54 | 0.71 | 0.39 | 10.25 | 8.55 | 1.70 | 0.33 | 0.79 | 0.59 | 0.07 | 450,407 | 147,392 | 21.12 | 6.64 | 0.58 | 0.49 |
| cond-topk-prefix-oracle-all | 32 | 0.78 | 0.73 | 0.72 | 0.74 | 14.81 | 8.81 | 6.00 | 0.94 | 0.77 | 0.76 | -0.01 | 416,981 | 133,322 | 88.56 | 16.27 | 0.82 | 0.77 |
| cond-topk-prefix-oracle-propose | 32 | 0.81 | 0.70 | 0.73 | 0.67 | 17.44 | 8.69 | 8.75 | 0.61 | 0.81 | 0.74 | 0.03 | 374,779 | 117,968 | 27.75 | 12.40 | 0.69 | 0.62 |

## Paired by seed (first arm minus second)

| comparison | metric | n | mean difference | 95% CI | p (sign-flip) | wins/losses |
| --- | --- | --- | --- | --- | --- | --- |
| knowledge (reference - no-knowledge) | late_reach | 40 | +5.415 | [+4.085, +6.815] | 0.0000 | 38/2 |
| knowledge (reference - no-knowledge) | peak | 40 | +7.750 | [+6.225, +9.300] | 0.0000 | 37/0 |
| knowledge (reference - no-knowledge) | drop | 40 | +1.925 | [+1.175, +2.775] | 0.0000 | 26/3 |
| knowledge (reference - no-knowledge) | zero_cycles | 40 | +1.025 | [+0.500, +1.700] | 0.0000 | 16/0 |
| knowledge (reference - no-knowledge) | cap | 40 | +0.220 | [+0.159, +0.282] | 0.0000 | 33/4 |
| knowledge (reference - no-knowledge) | cap_shallow | 40 | +0.177 | [+0.119, +0.235] | 0.0000 | 30/7 |
| knowledge (reference - no-knowledge) | cap_deep | 40 | +0.255 | [+0.173, +0.338] | 0.0000 | 29/0 |
| knowledge (reference - no-knowledge) | cover | 40 | +0.190 | [+0.154, +0.224] | 0.0000 | 36/0 |
| knowledge (reference - no-knowledge) | efficiency | 40 | -0.185 | [-0.242, -0.126] | 0.0000 | 7/31 |
| knowledge (reference - no-knowledge) | cap_big | 40 | +0.304 | [+0.239, +0.369] | 0.0000 | 38/2 |
| knowledge (reference - no-knowledge) | retention_20 | 40 | +0.046 | [+0.019, +0.075] | 0.0019 | 21/9 |
| knowledge (reference - no-knowledge) | admitted_late | 40 | +8.900 | [+7.850, +9.950] | 0.0000 | 40/0 |
| knowledge (reference - no-knowledge) | cap_gain | 40 | +0.003 | [-0.060, +0.062] | 0.9427 | 18/21 |
| knowledge (reference - no-knowledge) | cover_gain | 40 | +0.000 | [-0.036, +0.036] | 1.0000 | 14/15 |
| knowledge (reference - no-knowledge) | cap_deep_gain | 40 | +0.066 | [-0.014, +0.142] | 0.1172 | 22/10 |
| knowledge (reference - no-knowledge) | evals_total | 40 | -86753.775 | [-113308.200, -59765.850] | 0.0000 | 6/34 |
| policy (reference - no-policy) | late_reach | 40 | +2.835 | [+1.695, +4.035] | 0.0001 | 29/9 |
| policy (reference - no-policy) | peak | 40 | +3.100 | [+2.100, +4.200] | 0.0000 | 33/3 |
| policy (reference - no-policy) | drop | 40 | -0.075 | [-0.725, +0.575] | 0.8808 | 15/15 |
| policy (reference - no-policy) | zero_cycles | 40 | +0.275 | [-0.050, +0.600] | 0.1361 | 11/7 |
| policy (reference - no-policy) | cap | 40 | +0.129 | [+0.090, +0.169] | 0.0000 | 32/3 |
| policy (reference - no-policy) | cap_shallow | 40 | +0.098 | [+0.050, +0.146] | 0.0003 | 25/6 |
| policy (reference - no-policy) | cap_deep | 40 | +0.154 | [+0.099, +0.211] | 0.0000 | 25/1 |
| policy (reference - no-policy) | cover | 40 | +0.042 | [-0.002, +0.083] | 0.0664 | 17/10 |
| policy (reference - no-policy) | efficiency | 40 | +0.076 | [+0.011, +0.138] | 0.0265 | 25/13 |
| policy (reference - no-policy) | cap_big | 40 | +0.067 | [+0.028, +0.108] | 0.0026 | 21/12 |
| policy (reference - no-policy) | retention_20 | 40 | +0.006 | [-0.026, +0.039] | 0.7180 | 20/19 |
| policy (reference - no-policy) | admitted_late | 40 | +1.425 | [+0.050, +2.850] | 0.0643 | 22/18 |
| policy (reference - no-policy) | cap_gain | 40 | +0.010 | [-0.043, +0.063] | 0.7285 | 23/17 |
| policy (reference - no-policy) | cover_gain | 40 | -0.003 | [-0.035, +0.026] | 0.8627 | 16/16 |
| policy (reference - no-policy) | cap_deep_gain | 40 | +0.014 | [-0.051, +0.070] | 0.6939 | 18/14 |
| policy (reference - no-policy) | evals_total | 40 | -106927.450 | [-127502.725, -85992.550] | 0.0000 | 2/38 |
| amplification (reference - no-amplification) | late_reach | 40 | +2.695 | [+1.675, +3.810] | 0.0000 | 34/5 |
| amplification (reference - no-amplification) | peak | 40 | +2.800 | [+1.750, +3.975] | 0.0000 | 30/3 |
| amplification (reference - no-amplification) | drop | 40 | -0.200 | [-0.625, +0.225] | 0.4256 | 9/17 |
| amplification (reference - no-amplification) | zero_cycles | 40 | +0.325 | [+0.000, +0.650] | 0.0843 | 13/4 |
| amplification (reference - no-amplification) | cap | 40 | +0.028 | [-0.001, +0.058] | 0.0785 | 17/15 |
| amplification (reference - no-amplification) | cap_shallow | 40 | -0.018 | [-0.056, +0.021] | 0.4378 | 11/16 |
| amplification (reference - no-amplification) | cap_deep | 40 | +0.065 | [+0.011, +0.123] | 0.0355 | 14/8 |
| amplification (reference - no-amplification) | cover | 40 | -0.008 | [-0.032, +0.016] | 0.5426 | 9/12 |
| amplification (reference - no-amplification) | efficiency | 40 | +0.001 | [-0.038, +0.041] | 0.9609 | 17/19 |
| amplification (reference - no-amplification) | cap_big | 40 | +0.040 | [+0.004, +0.080] | 0.0524 | 18/14 |
| amplification (reference - no-amplification) | retention_20 | 40 | +0.011 | [-0.018, +0.036] | 0.4927 | 19/13 |
| amplification (reference - no-amplification) | admitted_late | 40 | +1.575 | [+0.450, +2.725] | 0.0129 | 23/13 |
| amplification (reference - no-amplification) | cap_gain | 40 | -0.003 | [-0.036, +0.031] | 0.8979 | 14/21 |
| amplification (reference - no-amplification) | cover_gain | 40 | -0.004 | [-0.030, +0.022] | 0.7827 | 12/13 |
| amplification (reference - no-amplification) | cap_deep_gain | 40 | +0.023 | [-0.029, +0.073] | 0.4233 | 15/11 |
| amplification (reference - no-amplification) | evals_total | 40 | +259442.525 | [+243373.750, +275717.675] | 0.0000 | 40/0 |
| amplification vs matched compute (reference - amp-matched-budget) | late_reach | 40 | +1.240 | [+0.370, +2.270] | 0.0070 | 24/13 |
| amplification vs matched compute (reference - amp-matched-budget) | peak | 40 | +1.300 | [+0.400, +2.425] | 0.0071 | 21/8 |
| amplification vs matched compute (reference - amp-matched-budget) | drop | 40 | -0.125 | [-0.650, +0.425] | 0.7222 | 11/15 |
| amplification vs matched compute (reference - amp-matched-budget) | zero_cycles | 40 | +0.075 | [-0.275, +0.400] | 0.7808 | 10/6 |
| amplification vs matched compute (reference - amp-matched-budget) | cap | 40 | +0.011 | [-0.012, +0.036] | 0.3802 | 17/16 |
| amplification vs matched compute (reference - amp-matched-budget) | cap_shallow | 40 | -0.014 | [-0.046, +0.018] | 0.4545 | 13/15 |
| amplification vs matched compute (reference - amp-matched-budget) | cap_deep | 40 | +0.032 | [-0.011, +0.076] | 0.1805 | 15/9 |
| amplification vs matched compute (reference - amp-matched-budget) | cover | 40 | -0.003 | [-0.020, +0.015] | 0.8019 | 7/8 |
| amplification vs matched compute (reference - amp-matched-budget) | efficiency | 40 | -0.009 | [-0.047, +0.029] | 0.6315 | 15/15 |
| amplification vs matched compute (reference - amp-matched-budget) | cap_big | 40 | +0.013 | [-0.023, +0.050] | 0.5269 | 15/17 |
| amplification vs matched compute (reference - amp-matched-budget) | retention_20 | 40 | +0.004 | [-0.027, +0.038] | 0.8180 | 17/14 |
| amplification vs matched compute (reference - amp-matched-budget) | admitted_late | 40 | +0.725 | [-0.750, +2.125] | 0.3561 | 22/15 |
| amplification vs matched compute (reference - amp-matched-budget) | cap_gain | 40 | -0.004 | [-0.032, +0.026] | 0.8246 | 15/19 |
| amplification vs matched compute (reference - amp-matched-budget) | cover_gain | 40 | -0.005 | [-0.025, +0.016] | 0.6469 | 9/12 |
| amplification vs matched compute (reference - amp-matched-budget) | cap_deep_gain | 40 | +0.019 | [-0.022, +0.060] | 0.4090 | 15/12 |
| amplification vs matched compute (reference - amp-matched-budget) | evals_total | 40 | +17300.725 | [+3509.325, +31211.700] | 0.0215 | 24/16 |
| recency (30) vs all history (recency - reference) | late_reach | 40 | -1.385 | [-2.655, -0.285] | 0.0240 | 11/24 |
| recency (30) vs all history (recency - reference) | peak | 40 | -0.600 | [-1.775, +0.400] | 0.3400 | 13/14 |
| recency (30) vs all history (recency - reference) | drop | 40 | +1.000 | [+0.175, +1.925] | 0.0318 | 24/9 |
| recency (30) vs all history (recency - reference) | zero_cycles | 40 | +0.900 | [+0.350, +1.475] | 0.0038 | 18/5 |
| recency (30) vs all history (recency - reference) | cap | 40 | -0.066 | [-0.104, -0.029] | 0.0013 | 6/30 |
| recency (30) vs all history (recency - reference) | cap_shallow | 40 | -0.101 | [-0.146, -0.057] | 0.0000 | 4/30 |
| recency (30) vs all history (recency - reference) | cap_deep | 40 | -0.037 | [-0.085, +0.011] | 0.1593 | 9/14 |
| recency (30) vs all history (recency - reference) | cover | 40 | -0.014 | [-0.041, +0.015] | 0.3720 | 10/13 |
| recency (30) vs all history (recency - reference) | efficiency | 40 | -0.093 | [-0.152, -0.038] | 0.0034 | 11/27 |
| recency (30) vs all history (recency - reference) | cap_big | 40 | -0.051 | [-0.093, -0.011] | 0.0194 | 11/20 |
| recency (30) vs all history (recency - reference) | retention_20 | 40 | +0.012 | [-0.037, +0.061] | 0.6480 | 20/19 |
| recency (30) vs all history (recency - reference) | admitted_late | 40 | -1.375 | [-2.500, -0.225] | 0.0266 | 9/24 |
| recency (30) vs all history (recency - reference) | cap_gain | 40 | +0.027 | [-0.026, +0.081] | 0.3404 | 19/20 |
| recency (30) vs all history (recency - reference) | cover_gain | 40 | -0.010 | [-0.046, +0.023] | 0.6021 | 13/14 |
| recency (30) vs all history (recency - reference) | cap_deep_gain | 40 | +0.015 | [-0.053, +0.087] | 0.6878 | 16/14 |
| recency (30) vs all history (recency - reference) | evals_total | 40 | +43997.175 | [+26034.000, +61698.125] | 0.0001 | 31/9 |
| recency 100 vs all history (recency-100 - reference) | late_reach | 40 | -1.735 | [-2.905, -0.720] | 0.0010 | 11/29 |
| recency 100 vs all history (recency-100 - reference) | peak | 40 | -1.000 | [-1.975, -0.175] | 0.0347 | 12/19 |
| recency 100 vs all history (recency-100 - reference) | drop | 40 | +0.900 | [+0.100, +1.850] | 0.0529 | 20/11 |
| recency 100 vs all history (recency-100 - reference) | zero_cycles | 40 | +0.375 | [-0.175, +1.025] | 0.2853 | 11/9 |
| recency 100 vs all history (recency-100 - reference) | cap | 40 | -0.031 | [-0.072, +0.011] | 0.1707 | 13/24 |
| recency 100 vs all history (recency-100 - reference) | cap_shallow | 40 | -0.052 | [-0.101, -0.002] | 0.0536 | 13/23 |
| recency 100 vs all history (recency-100 - reference) | cap_deep | 40 | -0.014 | [-0.058, +0.031] | 0.5810 | 11/14 |
| recency 100 vs all history (recency-100 - reference) | cover | 40 | +0.010 | [-0.008, +0.029] | 0.3033 | 9/5 |
| recency 100 vs all history (recency-100 - reference) | efficiency | 40 | -0.070 | [-0.126, -0.014] | 0.0217 | 13/23 |
| recency 100 vs all history (recency-100 - reference) | cap_big | 40 | -0.033 | [-0.078, +0.011] | 0.1635 | 14/21 |
| recency 100 vs all history (recency-100 - reference) | retention_20 | 40 | +0.018 | [-0.031, +0.069] | 0.4971 | 21/18 |
| recency 100 vs all history (recency-100 - reference) | admitted_late | 40 | -2.100 | [-3.275, -0.950] | 0.0010 | 11/28 |
| recency 100 vs all history (recency-100 - reference) | cap_gain | 40 | +0.029 | [-0.020, +0.077] | 0.2680 | 21/16 |
| recency 100 vs all history (recency-100 - reference) | cover_gain | 40 | +0.008 | [-0.012, +0.028] | 0.4549 | 12/7 |
| recency 100 vs all history (recency-100 - reference) | cap_deep_gain | 40 | -0.012 | [-0.064, +0.040] | 0.6869 | 15/16 |
| recency 100 vs all history (recency-100 - reference) | evals_total | 40 | +5990.550 | [-13139.650, +25925.900] | 0.5588 | 21/19 |
| recency 300 vs all history (recency-300 - reference) | late_reach | 40 | -0.385 | [-0.980, +0.130] | 0.2039 | 11/16 |
| recency 300 vs all history (recency-300 - reference) | peak | 40 | -0.125 | [-0.525, +0.250] | 0.6206 | 8/8 |
| recency 300 vs all history (recency-300 - reference) | drop | 40 | +0.475 | [+0.100, +0.900] | 0.0294 | 12/4 |
| recency 300 vs all history (recency-300 - reference) | zero_cycles | 40 | +0.100 | [-0.100, +0.325] | 0.5202 | 5/3 |
| recency 300 vs all history (recency-300 - reference) | cap | 40 | -0.032 | [-0.062, -0.006] | 0.0292 | 10/18 |
| recency 300 vs all history (recency-300 - reference) | cap_shallow | 40 | -0.062 | [-0.102, -0.026] | 0.0021 | 7/18 |
| recency 300 vs all history (recency-300 - reference) | cap_deep | 40 | -0.008 | [-0.035, +0.017] | 0.6144 | 7/9 |
| recency 300 vs all history (recency-300 - reference) | cover | 40 | +0.003 | [-0.008, +0.017] | 0.7491 | 2/3 |
| recency 300 vs all history (recency-300 - reference) | efficiency | 40 | -0.070 | [-0.117, -0.027] | 0.0040 | 7/18 |
| recency 300 vs all history (recency-300 - reference) | cap_big | 40 | -0.042 | [-0.072, -0.013] | 0.0081 | 8/23 |
| recency 300 vs all history (recency-300 - reference) | retention_20 | 40 | -0.007 | [-0.022, +0.008] | 0.4180 | 13/17 |
| recency 300 vs all history (recency-300 - reference) | admitted_late | 40 | -0.650 | [-1.500, +0.150] | 0.1592 | 12/19 |
| recency 300 vs all history (recency-300 - reference) | cap_gain | 40 | -0.030 | [-0.061, -0.001] | 0.0589 | 13/19 |
| recency 300 vs all history (recency-300 - reference) | cover_gain | 40 | +0.003 | [-0.008, +0.017] | 0.7491 | 2/3 |
| recency 300 vs all history (recency-300 - reference) | cap_deep_gain | 40 | -0.011 | [-0.041, +0.016] | 0.5082 | 10/10 |
| recency 300 vs all history (recency-300 - reference) | evals_total | 40 | +351.725 | [-6723.875, +8055.375] | 0.9307 | 20/20 |
| recency 100 vs 30 (recency-100 - recency) | late_reach | 40 | -0.350 | [-1.445, +0.670] | 0.5337 | 18/20 |
| recency 100 vs 30 (recency-100 - recency) | peak | 40 | -0.400 | [-1.425, +0.600] | 0.4878 | 15/15 |
| recency 100 vs 30 (recency-100 - recency) | drop | 40 | -0.100 | [-0.900, +0.675] | 0.8586 | 15/15 |
| recency 100 vs 30 (recency-100 - recency) | zero_cycles | 40 | -0.525 | [-1.050, +0.000] | 0.0765 | 8/15 |
| recency 100 vs 30 (recency-100 - recency) | cap | 40 | +0.035 | [+0.003, +0.069] | 0.0533 | 21/16 |
| recency 100 vs 30 (recency-100 - recency) | cap_shallow | 40 | +0.049 | [+0.006, +0.094] | 0.0398 | 21/11 |
| recency 100 vs 30 (recency-100 - recency) | cap_deep | 40 | +0.023 | [-0.024, +0.073] | 0.3945 | 12/12 |
| recency 100 vs 30 (recency-100 - recency) | cover | 40 | +0.024 | [-0.004, +0.051] | 0.1099 | 17/10 |
| recency 100 vs 30 (recency-100 - recency) | efficiency | 40 | +0.023 | [-0.031, +0.080] | 0.4359 | 22/16 |
| recency 100 vs 30 (recency-100 - recency) | cap_big | 40 | +0.017 | [-0.025, +0.066] | 0.4792 | 15/21 |
| recency 100 vs 30 (recency-100 - recency) | retention_20 | 40 | +0.006 | [-0.035, +0.047] | 0.7770 | 19/19 |
| recency 100 vs 30 (recency-100 - recency) | admitted_late | 40 | -0.725 | [-1.850, +0.350] | 0.2294 | 18/19 |
| recency 100 vs 30 (recency-100 - recency) | cap_gain | 40 | +0.002 | [-0.047, +0.048] | 0.9475 | 20/17 |
| recency 100 vs 30 (recency-100 - recency) | cover_gain | 40 | +0.018 | [-0.014, +0.053] | 0.3296 | 17/9 |
| recency 100 vs 30 (recency-100 - recency) | cap_deep_gain | 40 | -0.027 | [-0.109, +0.047] | 0.5368 | 12/16 |
| recency 100 vs 30 (recency-100 - recency) | evals_total | 40 | -38006.625 | [-56210.700, -20754.550] | 0.0002 | 12/28 |
| recency 300 vs 30 (recency-300 - recency) | late_reach | 40 | +1.000 | [-0.390, +2.540] | 0.2008 | 24/14 |
| recency 300 vs 30 (recency-300 - recency) | peak | 40 | +0.475 | [-0.675, +1.750] | 0.5015 | 17/13 |
| recency 300 vs 30 (recency-300 - recency) | drop | 40 | -0.525 | [-1.525, +0.450] | 0.3467 | 10/21 |
| recency 300 vs 30 (recency-300 - recency) | zero_cycles | 40 | -0.800 | [-1.400, -0.200] | 0.0167 | 7/18 |
| recency 300 vs 30 (recency-300 - recency) | cap | 40 | +0.034 | [-0.004, +0.075] | 0.1067 | 28/8 |
| recency 300 vs 30 (recency-300 - recency) | cap_shallow | 40 | +0.039 | [-0.009, +0.089] | 0.1454 | 23/11 |
| recency 300 vs 30 (recency-300 - recency) | cap_deep | 40 | +0.029 | [-0.021, +0.083] | 0.3090 | 14/8 |
| recency 300 vs 30 (recency-300 - recency) | cover | 40 | +0.017 | [-0.013, +0.045] | 0.2860 | 13/9 |
| recency 300 vs 30 (recency-300 - recency) | efficiency | 40 | +0.023 | [-0.027, +0.078] | 0.4159 | 21/17 |
| recency 300 vs 30 (recency-300 - recency) | cap_big | 40 | +0.009 | [-0.027, +0.047] | 0.6518 | 20/16 |
| recency 300 vs 30 (recency-300 - recency) | retention_20 | 40 | -0.019 | [-0.065, +0.029] | 0.4513 | 19/21 |
| recency 300 vs 30 (recency-300 - recency) | admitted_late | 40 | +0.725 | [-0.275, +1.750] | 0.1852 | 18/12 |
| recency 300 vs 30 (recency-300 - recency) | cap_gain | 40 | -0.057 | [-0.119, +0.004] | 0.0832 | 17/22 |
| recency 300 vs 30 (recency-300 - recency) | cover_gain | 40 | +0.014 | [-0.022, +0.050] | 0.4838 | 14/12 |
| recency 300 vs 30 (recency-300 - recency) | cap_deep_gain | 40 | -0.026 | [-0.102, +0.045] | 0.5188 | 14/14 |
| recency 300 vs 30 (recency-300 - recency) | evals_total | 40 | -43645.450 | [-60404.450, -27418.100] | 0.0000 | 7/33 |
| a fresher curriculum (fresh - reference) | late_reach | 40 | -1.650 | [-2.675, -0.730] | 0.0015 | 12/26 |
| a fresher curriculum (fresh - reference) | peak | 40 | -0.750 | [-1.725, +0.125] | 0.1385 | 12/16 |
| a fresher curriculum (fresh - reference) | drop | 40 | +1.100 | [-0.100, +2.375] | 0.0982 | 18/12 |
| a fresher curriculum (fresh - reference) | zero_cycles | 40 | -1.050 | [-1.725, -0.525] | 0.0000 | 0/16 |
| a fresher curriculum (fresh - reference) | cap | 40 | +0.014 | [-0.019, +0.048] | 0.4289 | 18/14 |
| a fresher curriculum (fresh - reference) | cap_shallow | 40 | +0.074 | [+0.026, +0.125] | 0.0054 | 18/8 |
| a fresher curriculum (fresh - reference) | cap_deep | 40 | -0.033 | [-0.078, +0.011] | 0.1785 | 9/17 |
| a fresher curriculum (fresh - reference) | cover | 40 | +0.035 | [+0.006, +0.065] | 0.0257 | 18/8 |
| a fresher curriculum (fresh - reference) | efficiency | 40 | +0.038 | [-0.011, +0.088] | 0.1383 | 21/15 |
| a fresher curriculum (fresh - reference) | cap_big | 40 | +0.031 | [-0.009, +0.069] | 0.1516 | 20/13 |
| a fresher curriculum (fresh - reference) | retention_20 | 40 | +0.009 | [-0.024, +0.046] | 0.6386 | 16/17 |
| a fresher curriculum (fresh - reference) | admitted_late | 40 | +0.125 | [-1.175, +1.425] | 0.8806 | 20/17 |
| a fresher curriculum (fresh - reference) | cap_gain | 40 | +0.028 | [-0.019, +0.078] | 0.2699 | 22/14 |
| a fresher curriculum (fresh - reference) | cover_gain | 40 | +0.026 | [+0.000, +0.055] | 0.0738 | 20/8 |
| a fresher curriculum (fresh - reference) | cap_deep_gain | 40 | -0.005 | [-0.062, +0.056] | 0.8962 | 13/19 |
| a fresher curriculum (fresh - reference) | evals_total | 40 | -150017.700 | [-167487.650, -133900.000] | 0.0000 | 0/40 |
| smooth recency, half-life ~100 programs (decay-100 - reference) | late_reach | 40 | -0.265 | [-0.935, +0.360] | 0.4489 | 18/20 |
| smooth recency, half-life ~100 programs (decay-100 - reference) | peak | 40 | -0.200 | [-1.000, +0.500] | 0.6652 | 14/13 |
| smooth recency, half-life ~100 programs (decay-100 - reference) | drop | 40 | +0.000 | [-0.500, +0.500] | 1.0000 | 15/11 |
| smooth recency, half-life ~100 programs (decay-100 - reference) | zero_cycles | 40 | +0.125 | [-0.175, +0.450] | 0.5471 | 10/8 |
| smooth recency, half-life ~100 programs (decay-100 - reference) | cap | 40 | -0.004 | [-0.038, +0.032] | 0.8296 | 13/19 |
| smooth recency, half-life ~100 programs (decay-100 - reference) | cap_shallow | 40 | -0.029 | [-0.075, +0.021] | 0.2820 | 10/19 |
| smooth recency, half-life ~100 programs (decay-100 - reference) | cap_deep | 40 | +0.015 | [-0.033, +0.058] | 0.5489 | 16/9 |
| smooth recency, half-life ~100 programs (decay-100 - reference) | cover | 40 | +0.012 | [-0.018, +0.044] | 0.4761 | 10/8 |
| smooth recency, half-life ~100 programs (decay-100 - reference) | efficiency | 40 | -0.041 | [-0.095, +0.014] | 0.1611 | 13/22 |
| smooth recency, half-life ~100 programs (decay-100 - reference) | cap_big | 40 | +0.010 | [-0.024, +0.044] | 0.5895 | 16/11 |
| smooth recency, half-life ~100 programs (decay-100 - reference) | retention_20 | 40 | -0.009 | [-0.055, +0.040] | 0.7366 | 14/20 |
| smooth recency, half-life ~100 programs (decay-100 - reference) | admitted_late | 40 | -0.600 | [-1.825, +0.625] | 0.3695 | 17/21 |
| smooth recency, half-life ~100 programs (decay-100 - reference) | cap_gain | 40 | -0.002 | [-0.041, +0.037] | 0.9125 | 15/20 |
| smooth recency, half-life ~100 programs (decay-100 - reference) | cover_gain | 40 | +0.006 | [-0.023, +0.036] | 0.7566 | 11/12 |
| smooth recency, half-life ~100 programs (decay-100 - reference) | cap_deep_gain | 40 | +0.005 | [-0.050, +0.055] | 0.8581 | 16/12 |
| smooth recency, half-life ~100 programs (decay-100 - reference) | evals_total | 40 | -2986.775 | [-17315.475, +12532.225] | 0.7055 | 17/23 |
| smooth recency, half-life ~350 programs (decay-350 - reference) | late_reach | 40 | -0.110 | [-0.590, +0.330] | 0.6825 | 19/15 |
| smooth recency, half-life ~350 programs (decay-350 - reference) | peak | 40 | -0.075 | [-0.700, +0.400] | 0.8989 | 13/8 |
| smooth recency, half-life ~350 programs (decay-350 - reference) | drop | 40 | +0.275 | [-0.075, +0.600] | 0.1621 | 17/8 |
| smooth recency, half-life ~350 programs (decay-350 - reference) | zero_cycles | 40 | +0.200 | [+0.000, +0.400] | 0.0972 | 9/3 |
| smooth recency, half-life ~350 programs (decay-350 - reference) | cap | 40 | +0.006 | [-0.021, +0.035] | 0.7089 | 14/14 |
| smooth recency, half-life ~350 programs (decay-350 - reference) | cap_shallow | 40 | +0.010 | [-0.025, +0.050] | 0.6750 | 10/12 |
| smooth recency, half-life ~350 programs (decay-350 - reference) | cap_deep | 40 | +0.002 | [-0.034, +0.034] | 0.9580 | 14/6 |
| smooth recency, half-life ~350 programs (decay-350 - reference) | cover | 40 | -0.005 | [-0.026, +0.016] | 0.6490 | 7/7 |
| smooth recency, half-life ~350 programs (decay-350 - reference) | efficiency | 40 | +0.009 | [-0.022, +0.041] | 0.5793 | 14/14 |
| smooth recency, half-life ~350 programs (decay-350 - reference) | cap_big | 40 | +0.008 | [-0.024, +0.041] | 0.6786 | 17/13 |
| smooth recency, half-life ~350 programs (decay-350 - reference) | retention_20 | 40 | +0.009 | [-0.027, +0.045] | 0.6670 | 17/14 |
| smooth recency, half-life ~350 programs (decay-350 - reference) | admitted_late | 40 | -0.525 | [-1.450, +0.400] | 0.3130 | 16/19 |
| smooth recency, half-life ~350 programs (decay-350 - reference) | cap_gain | 40 | +0.000 | [-0.033, +0.033] | 1.0000 | 18/16 |
| smooth recency, half-life ~350 programs (decay-350 - reference) | cover_gain | 40 | -0.016 | [-0.034, +0.002] | 0.1053 | 5/14 |
| smooth recency, half-life ~350 programs (decay-350 - reference) | cap_deep_gain | 40 | -0.012 | [-0.057, +0.028] | 0.6387 | 14/11 |
| smooth recency, half-life ~350 programs (decay-350 - reference) | evals_total | 40 | -1566.975 | [-12661.775, +9070.150] | 0.7910 | 20/20 |
| macros up to 24 steps (macro-24 - reference) | late_reach | 40 | -0.025 | [-0.150, +0.060] | 1.0000 | 2/1 |
| macros up to 24 steps (macro-24 - reference) | peak | 40 | +0.000 | [-0.200, +0.175] | 1.0000 | 2/1 |
| macros up to 24 steps (macro-24 - reference) | drop | 40 | +0.075 | [+0.000, +0.200] | 0.5041 | 2/0 |
| macros up to 24 steps (macro-24 - reference) | zero_cycles | 40 | +0.000 | [+0.000, +0.000] | 1.0000 | 0/0 |
| macros up to 24 steps (macro-24 - reference) | cap | 40 | +0.001 | [-0.002, +0.006] | 0.7438 | 2/1 |
| macros up to 24 steps (macro-24 - reference) | cap_shallow | 40 | +0.000 | [+0.000, +0.000] | 1.0000 | 0/0 |
| macros up to 24 steps (macro-24 - reference) | cap_deep | 40 | +0.002 | [-0.004, +0.010] | 0.7438 | 2/1 |
| macros up to 24 steps (macro-24 - reference) | cover | 40 | +0.002 | [+0.000, +0.006] | 0.5038 | 2/0 |
| macros up to 24 steps (macro-24 - reference) | efficiency | 40 | -0.000 | [-0.003, +0.002] | 1.0000 | 1/1 |
| macros up to 24 steps (macro-24 - reference) | cap_big | 40 | -0.001 | [-0.003, +0.002] | 1.0000 | 1/1 |
| macros up to 24 steps (macro-24 - reference) | retention_20 | 40 | +0.005 | [+0.001, +0.012] | 0.1232 | 4/0 |
| macros up to 24 steps (macro-24 - reference) | admitted_late | 40 | +0.000 | [-0.225, +0.200] | 1.0000 | 4/3 |
| macros up to 24 steps (macro-24 - reference) | cap_gain | 40 | +0.001 | [-0.002, +0.006] | 0.7438 | 2/1 |
| macros up to 24 steps (macro-24 - reference) | cover_gain | 40 | +0.002 | [+0.000, +0.006] | 0.5038 | 2/0 |
| macros up to 24 steps (macro-24 - reference) | cap_deep_gain | 40 | +0.002 | [-0.004, +0.010] | 0.7438 | 2/1 |
| macros up to 24 steps (macro-24 - reference) | evals_total | 40 | -640.125 | [-1907.025, +461.150] | 0.2556 | 1/8 |
| 32 candidates a cycle (mine-32 - reference) | late_reach | 40 | +0.165 | [-0.315, +0.635] | 0.5259 | 17/12 |
| 32 candidates a cycle (mine-32 - reference) | peak | 40 | +0.125 | [-0.275, +0.500] | 0.6248 | 12/7 |
| 32 candidates a cycle (mine-32 - reference) | drop | 40 | +0.025 | [-0.400, +0.450] | 1.0000 | 9/9 |
| 32 candidates a cycle (mine-32 - reference) | zero_cycles | 40 | -0.175 | [-0.500, +0.150] | 0.3953 | 3/7 |
| 32 candidates a cycle (mine-32 - reference) | cap | 40 | +0.014 | [-0.002, +0.033] | 0.1294 | 14/8 |
| 32 candidates a cycle (mine-32 - reference) | cap_shallow | 40 | +0.006 | [-0.010, +0.025] | 0.6100 | 7/5 |
| 32 candidates a cycle (mine-32 - reference) | cap_deep | 40 | +0.021 | [-0.007, +0.050] | 0.1872 | 11/6 |
| 32 candidates a cycle (mine-32 - reference) | cover | 40 | +0.026 | [+0.008, +0.049] | 0.0059 | 10/3 |
| 32 candidates a cycle (mine-32 - reference) | efficiency | 40 | -0.002 | [-0.022, +0.020] | 0.8795 | 9/10 |
| 32 candidates a cycle (mine-32 - reference) | cap_big | 40 | +0.003 | [-0.013, +0.021] | 0.7609 | 11/11 |
| 32 candidates a cycle (mine-32 - reference) | retention_20 | 40 | +0.013 | [-0.007, +0.032] | 0.2115 | 16/10 |
| 32 candidates a cycle (mine-32 - reference) | admitted_late | 40 | +3.125 | [+1.825, +4.550] | 0.0000 | 27/5 |
| 32 candidates a cycle (mine-32 - reference) | cap_gain | 40 | +0.014 | [-0.007, +0.035] | 0.2085 | 18/9 |
| 32 candidates a cycle (mine-32 - reference) | cover_gain | 40 | +0.020 | [+0.003, +0.044] | 0.0535 | 9/4 |
| 32 candidates a cycle (mine-32 - reference) | cap_deep_gain | 40 | +0.004 | [-0.034, +0.041] | 0.8794 | 9/10 |
| 32 candidates a cycle (mine-32 - reference) | evals_total | 40 | -11648.675 | [-20450.500, -3307.175] | 0.0105 | 11/26 |
| a slower world (1 routine a cycle) (world-slow - reference) | late_reach | 40 | +0.065 | [-1.330, +1.470] | 0.9376 | 19/20 |
| a slower world (1 routine a cycle) (world-slow - reference) | peak | 40 | +0.525 | [-0.850, +1.800] | 0.4754 | 18/17 |
| a slower world (1 routine a cycle) (world-slow - reference) | drop | 40 | +0.750 | [-0.450, +1.900] | 0.2476 | 19/15 |
| a slower world (1 routine a cycle) (world-slow - reference) | zero_cycles | 40 | +0.300 | [-0.600, +1.125] | 0.5583 | 13/10 |
| a slower world (1 routine a cycle) (world-slow - reference) | cap | 40 | -0.024 | [-0.102, +0.057] | 0.5719 | 13/24 |
| a slower world (1 routine a cycle) (world-slow - reference) | cap_shallow | 40 | -0.002 | [-0.091, +0.088] | 0.9782 | 18/19 |
| a slower world (1 routine a cycle) (world-slow - reference) | cap_deep | 40 | -0.041 | [-0.128, +0.047] | 0.3799 | 14/20 |
| a slower world (1 routine a cycle) (world-slow - reference) | cover | 40 | +0.001 | [-0.044, +0.047] | 0.9621 | 14/20 |
| a slower world (1 routine a cycle) (world-slow - reference) | efficiency | 40 | +0.009 | [-0.077, +0.092] | 0.8373 | 20/19 |
| a slower world (1 routine a cycle) (world-slow - reference) | cap_big | 40 | -0.044 | [-0.126, +0.039] | 0.3084 | 16/21 |
| a slower world (1 routine a cycle) (world-slow - reference) | retention_20 | 40 | +0.021 | [-0.026, +0.067] | 0.3911 | 18/15 |
| a slower world (1 routine a cycle) (world-slow - reference) | admitted_late | 40 | -2.000 | [-3.400, -0.700] | 0.0071 | 15/23 |
| a slower world (1 routine a cycle) (world-slow - reference) | cap_gain | 40 | -0.046 | [-0.166, +0.072] | 0.4553 | 16/21 |
| a slower world (1 routine a cycle) (world-slow - reference) | cover_gain | 40 | +0.005 | [-0.059, +0.071] | 0.8845 | 19/14 |
| a slower world (1 routine a cycle) (world-slow - reference) | cap_deep_gain | 40 | -0.127 | [-0.267, +0.018] | 0.0969 | 14/21 |
| a slower world (1 routine a cycle) (world-slow - reference) | evals_total | 40 | -16067.975 | [-44312.975, +11225.575] | 0.2769 | 20/19 |
| a search that reads the task (conditioned - reference) (conditioned - reference) | late_reach | 40 | -1.235 | [-2.370, -0.215] | 0.0257 | 12/27 |
| a search that reads the task (conditioned - reference) (conditioned - reference) | peak | 40 | -1.150 | [-2.425, -0.050] | 0.0704 | 14/16 |
| a search that reads the task (conditioned - reference) (conditioned - reference) | drop | 40 | +0.500 | [-0.100, +1.100] | 0.1437 | 21/10 |
| a search that reads the task (conditioned - reference) (conditioned - reference) | zero_cycles | 40 | -0.150 | [-0.750, +0.325] | 0.7366 | 8/8 |
| a search that reads the task (conditioned - reference) (conditioned - reference) | cap | 40 | +0.016 | [-0.020, +0.053] | 0.3981 | 23/12 |
| a search that reads the task (conditioned - reference) (conditioned - reference) | cap_shallow | 40 | +0.048 | [+0.011, +0.082] | 0.0136 | 21/5 |
| a search that reads the task (conditioned - reference) (conditioned - reference) | cap_deep | 40 | -0.009 | [-0.070, +0.051] | 0.7983 | 14/12 |
| a search that reads the task (conditioned - reference) (conditioned - reference) | cover | 40 | -0.035 | [-0.075, +0.007] | 0.1116 | 12/17 |
| a search that reads the task (conditioned - reference) (conditioned - reference) | efficiency | 40 | +0.045 | [-0.003, +0.092] | 0.0749 | 22/14 |
| a search that reads the task (conditioned - reference) (conditioned - reference) | cap_big | 40 | -0.021 | [-0.071, +0.029] | 0.4423 | 16/16 |
| a search that reads the task (conditioned - reference) (conditioned - reference) | retention_20 | 40 | +0.013 | [-0.029, +0.055] | 0.5772 | 18/18 |
| a search that reads the task (conditioned - reference) (conditioned - reference) | admitted_late | 40 | -1.600 | [-2.775, -0.350] | 0.0197 | 10/27 |
| a search that reads the task (conditioned - reference) (conditioned - reference) | cap_gain | 40 | -0.003 | [-0.049, +0.042] | 0.9050 | 20/19 |
| a search that reads the task (conditioned - reference) (conditioned - reference) | cover_gain | 40 | -0.002 | [-0.034, +0.029] | 0.8945 | 16/13 |
| a search that reads the task (conditioned - reference) (conditioned - reference) | cap_deep_gain | 40 | -0.036 | [-0.107, +0.032] | 0.3369 | 15/16 |
| a search that reads the task (conditioned - reference) (conditioned - reference) | evals_total | 40 | -59987.150 | [-78616.700, -40372.375] | 0.0000 | 5/35 |
| ... and tries only its best symbols (cond-topk - reference) (cond-topk - reference) | late_reach | 80 | +1.485 | [+0.733, +2.348] | 0.0002 | 47/28 |
| ... and tries only its best symbols (cond-topk - reference) (cond-topk - reference) | peak | 80 | +1.788 | [+1.087, +2.538] | 0.0000 | 51/18 |
| ... and tries only its best symbols (cond-topk - reference) (cond-topk - reference) | drop | 80 | +0.438 | [+0.013, +0.863] | 0.0525 | 34/23 |
| ... and tries only its best symbols (cond-topk - reference) (cond-topk - reference) | zero_cycles | 80 | -0.025 | [-0.237, +0.200] | 0.9151 | 15/21 |
| ... and tries only its best symbols (cond-topk - reference) (cond-topk - reference) | cap | 80 | +0.090 | [+0.065, +0.117] | 0.0000 | 57/15 |
| ... and tries only its best symbols (cond-topk - reference) (cond-topk - reference) | cap_shallow | 80 | +0.071 | [+0.037, +0.104] | 0.0001 | 48/16 |
| ... and tries only its best symbols (cond-topk - reference) (cond-topk - reference) | cap_deep | 80 | +0.106 | [+0.068, +0.149] | 0.0000 | 44/10 |
| ... and tries only its best symbols (cond-topk - reference) (cond-topk - reference) | cover | 80 | -0.040 | [-0.068, -0.013] | 0.0061 | 21/40 |
| ... and tries only its best symbols (cond-topk - reference) (cond-topk - reference) | efficiency | 80 | +0.090 | [+0.052, +0.128] | 0.0000 | 54/21 |
| ... and tries only its best symbols (cond-topk - reference) (cond-topk - reference) | cap_big | 80 | +0.050 | [+0.015, +0.084] | 0.0049 | 45/30 |
| ... and tries only its best symbols (cond-topk - reference) (cond-topk - reference) | retention_20 | 80 | -0.002 | [-0.031, +0.028] | 0.8923 | 35/41 |
| ... and tries only its best symbols (cond-topk - reference) (cond-topk - reference) | admitted_late | 80 | -1.000 | [-1.962, -0.025] | 0.0470 | 30/40 |
| ... and tries only its best symbols (cond-topk - reference) (cond-topk - reference) | cap_gain | 80 | -0.027 | [-0.062, +0.006] | 0.1256 | 34/40 |
| ... and tries only its best symbols (cond-topk - reference) (cond-topk - reference) | cover_gain | 80 | -0.019 | [-0.044, +0.005] | 0.1437 | 28/33 |
| ... and tries only its best symbols (cond-topk - reference) (cond-topk - reference) | cap_deep_gain | 80 | -0.043 | [-0.091, +0.005] | 0.0932 | 30/37 |
| ... and tries only its best symbols (cond-topk - reference) (cond-topk - reference) | evals_total | 80 | -120258.812 | [-136288.725, -103736.825] | 0.0000 | 4/76 |
| pruning, given that it reads the task (cond-topk - conditioned) (cond-topk - conditioned) | late_reach | 40 | +2.460 | [+1.340, +3.730] | 0.0000 | 29/6 |
| pruning, given that it reads the task (cond-topk - conditioned) (cond-topk - conditioned) | peak | 40 | +2.650 | [+1.500, +3.950] | 0.0000 | 28/5 |
| pruning, given that it reads the task (cond-topk - conditioned) (cond-topk - conditioned) | drop | 40 | +0.150 | [-0.500, +0.775] | 0.7052 | 14/16 |
| pruning, given that it reads the task (cond-topk - conditioned) (cond-topk - conditioned) | zero_cycles | 40 | +0.100 | [-0.400, +0.775] | 0.8711 | 5/10 |
| pruning, given that it reads the task (cond-topk - conditioned) (cond-topk - conditioned) | cap | 40 | +0.060 | [+0.026, +0.097] | 0.0018 | 20/11 |
| pruning, given that it reads the task (cond-topk - conditioned) (cond-topk - conditioned) | cap_shallow | 40 | +0.011 | [-0.025, +0.049] | 0.6116 | 11/10 |
| pruning, given that it reads the task (cond-topk - conditioned) (cond-topk - conditioned) | cap_deep | 40 | +0.101 | [+0.044, +0.165] | 0.0014 | 19/6 |
| pruning, given that it reads the task (cond-topk - conditioned) (cond-topk - conditioned) | cover | 40 | -0.004 | [-0.028, +0.025] | 0.8184 | 6/16 |
| pruning, given that it reads the task (cond-topk - conditioned) (cond-topk - conditioned) | efficiency | 40 | +0.012 | [-0.026, +0.053] | 0.5555 | 19/15 |
| pruning, given that it reads the task (cond-topk - conditioned) (cond-topk - conditioned) | cap_big | 40 | +0.061 | [+0.027, +0.096] | 0.0014 | 25/11 |
| pruning, given that it reads the task (cond-topk - conditioned) (cond-topk - conditioned) | retention_20 | 40 | -0.026 | [-0.064, +0.014] | 0.2091 | 13/23 |
| pruning, given that it reads the task (cond-topk - conditioned) (cond-topk - conditioned) | admitted_late | 40 | +0.750 | [-0.475, +1.975] | 0.2594 | 21/12 |
| pruning, given that it reads the task (cond-topk - conditioned) (cond-topk - conditioned) | cap_gain | 40 | -0.038 | [-0.082, +0.005] | 0.0983 | 15/23 |
| pruning, given that it reads the task (cond-topk - conditioned) (cond-topk - conditioned) | cover_gain | 40 | -0.008 | [-0.042, +0.028] | 0.6993 | 8/14 |
| pruning, given that it reads the task (cond-topk - conditioned) (cond-topk - conditioned) | cap_deep_gain | 40 | -0.037 | [-0.107, +0.032] | 0.3219 | 12/22 |
| pruning, given that it reads the task (cond-topk - conditioned) (cond-topk - conditioned) | evals_total | 40 | -68043.150 | [-89464.750, -47989.350] | 0.0000 | 8/32 |
| macros of macros (hier - reference) (hier - reference) | late_reach | 40 | +0.255 | [-0.060, +0.595] | 0.1526 | 12/8 |
| macros of macros (hier - reference) (hier - reference) | peak | 40 | +0.200 | [-0.050, +0.475] | 0.2169 | 10/7 |
| macros of macros (hier - reference) (hier - reference) | drop | 40 | +0.175 | [-0.225, +0.575] | 0.4711 | 11/5 |
| macros of macros (hier - reference) (hier - reference) | zero_cycles | 40 | -0.100 | [-0.425, +0.200] | 0.6600 | 3/5 |
| macros of macros (hier - reference) (hier - reference) | cap | 40 | +0.001 | [-0.013, +0.014] | 1.0000 | 9/8 |
| macros of macros (hier - reference) (hier - reference) | cap_shallow | 40 | -0.005 | [-0.016, +0.004] | 0.5161 | 3/4 |
| macros of macros (hier - reference) (hier - reference) | cap_deep | 40 | +0.005 | [-0.020, +0.030] | 0.7645 | 9/6 |
| macros of macros (hier - reference) (hier - reference) | cover | 40 | +0.011 | [+0.003, +0.021] | 0.0151 | 7/0 |
| macros of macros (hier - reference) (hier - reference) | efficiency | 40 | -0.005 | [-0.021, +0.011] | 0.5711 | 7/9 |
| macros of macros (hier - reference) (hier - reference) | cap_big | 40 | +0.002 | [-0.007, +0.013] | 0.7611 | 8/8 |
| macros of macros (hier - reference) (hier - reference) | retention_20 | 40 | +0.005 | [-0.006, +0.016] | 0.4244 | 7/8 |
| macros of macros (hier - reference) (hier - reference) | admitted_late | 40 | +1.525 | [+0.650, +2.525] | 0.0013 | 17/4 |
| macros of macros (hier - reference) (hier - reference) | cap_gain | 40 | -0.005 | [-0.021, +0.011] | 0.6002 | 9/10 |
| macros of macros (hier - reference) (hier - reference) | cover_gain | 40 | +0.006 | [+0.000, +0.013] | 0.1082 | 6/1 |
| macros of macros (hier - reference) (hier - reference) | cap_deep_gain | 40 | -0.014 | [-0.041, +0.013] | 0.3586 | 6/9 |
| macros of macros (hier - reference) (hier - reference) | evals_total | 40 | -7905.275 | [-15470.325, -929.550] | 0.0405 | 10/18 |
| macros of macros under pruning (cond-topk-hier - cond-topk) (cond-topk-hier - cond-topk) | late_reach | 40 | -0.180 | [-1.260, +0.740] | 0.7620 | 11/14 |
| macros of macros under pruning (cond-topk-hier - cond-topk) (cond-topk-hier - cond-topk) | peak | 40 | -0.050 | [-0.875, +0.600] | 0.9599 | 8/10 |
| macros of macros under pruning (cond-topk-hier - cond-topk) (cond-topk-hier - cond-topk) | drop | 40 | +0.025 | [-0.675, +0.700] | 1.0000 | 9/6 |
| macros of macros under pruning (cond-topk-hier - cond-topk) (cond-topk-hier - cond-topk) | zero_cycles | 40 | -0.200 | [-0.675, +0.150] | 0.6025 | 4/5 |
| macros of macros under pruning (cond-topk-hier - cond-topk) (cond-topk-hier - cond-topk) | cap | 40 | -0.009 | [-0.026, +0.007] | 0.3344 | 10/15 |
| macros of macros under pruning (cond-topk-hier - cond-topk) (cond-topk-hier - cond-topk) | cap_shallow | 40 | +0.003 | [-0.017, +0.026] | 0.9202 | 9/14 |
| macros of macros under pruning (cond-topk-hier - cond-topk) (cond-topk-hier - cond-topk) | cap_deep | 40 | -0.017 | [-0.057, +0.015] | 0.4384 | 10/9 |
| macros of macros under pruning (cond-topk-hier - cond-topk) (cond-topk-hier - cond-topk) | cover | 40 | -0.001 | [-0.011, +0.012] | 1.0000 | 4/6 |
| macros of macros under pruning (cond-topk-hier - cond-topk) (cond-topk-hier - cond-topk) | efficiency | 40 | +0.004 | [-0.022, +0.033] | 0.7901 | 11/15 |
| macros of macros under pruning (cond-topk-hier - cond-topk) (cond-topk-hier - cond-topk) | cap_big | 40 | +0.002 | [-0.014, +0.020] | 0.8069 | 14/14 |
| macros of macros under pruning (cond-topk-hier - cond-topk) (cond-topk-hier - cond-topk) | retention_20 | 40 | -0.003 | [-0.033, +0.026] | 0.8849 | 16/12 |
| macros of macros under pruning (cond-topk-hier - cond-topk) (cond-topk-hier - cond-topk) | admitted_late | 40 | +2.225 | [+1.225, +3.275] | 0.0002 | 27/5 |
| macros of macros under pruning (cond-topk-hier - cond-topk) (cond-topk-hier - cond-topk) | cap_gain | 40 | +0.005 | [-0.014, +0.024] | 0.6240 | 13/14 |
| macros of macros under pruning (cond-topk-hier - cond-topk) (cond-topk-hier - cond-topk) | cover_gain | 40 | -0.004 | [-0.014, +0.007] | 0.5152 | 3/7 |
| macros of macros under pruning (cond-topk-hier - cond-topk) (cond-topk-hier - cond-topk) | cap_deep_gain | 40 | +0.005 | [-0.033, +0.040] | 0.8394 | 15/11 |
| macros of macros under pruning (cond-topk-hier - cond-topk) (cond-topk-hier - cond-topk) | evals_total | 40 | +7045.200 | [-7903.375, +22477.975] | 0.3921 | 19/15 |
| both together (cond-topk-hier - reference) (cond-topk-hier - reference) | late_reach | 40 | +1.045 | [+0.265, +1.885] | 0.0144 | 25/12 |
| both together (cond-topk-hier - reference) (cond-topk-hier - reference) | peak | 40 | +1.450 | [+0.650, +2.250] | 0.0012 | 26/9 |
| both together (cond-topk-hier - reference) (cond-topk-hier - reference) | drop | 40 | +0.675 | [-0.150, +1.525] | 0.1446 | 22/10 |
| both together (cond-topk-hier - reference) (cond-topk-hier - reference) | zero_cycles | 40 | -0.250 | [-0.700, +0.150] | 0.3654 | 5/10 |
| both together (cond-topk-hier - reference) (cond-topk-hier - reference) | cap | 40 | +0.068 | [+0.035, +0.104] | 0.0003 | 25/13 |
| both together (cond-topk-hier - reference) (cond-topk-hier - reference) | cap_shallow | 40 | +0.061 | [+0.014, +0.109] | 0.0199 | 24/12 |
| both together (cond-topk-hier - reference) (cond-topk-hier - reference) | cap_deep | 40 | +0.075 | [+0.034, +0.119] | 0.0010 | 23/9 |
| both together (cond-topk-hier - reference) (cond-topk-hier - reference) | cover | 40 | -0.040 | [-0.083, +0.005] | 0.0871 | 11/20 |
| both together (cond-topk-hier - reference) (cond-topk-hier - reference) | efficiency | 40 | +0.061 | [+0.007, +0.113] | 0.0335 | 26/13 |
| both together (cond-topk-hier - reference) (cond-topk-hier - reference) | cap_big | 40 | +0.043 | [-0.004, +0.091] | 0.0921 | 24/14 |
| both together (cond-topk-hier - reference) (cond-topk-hier - reference) | retention_20 | 40 | -0.016 | [-0.065, +0.033] | 0.5149 | 18/20 |
| both together (cond-topk-hier - reference) (cond-topk-hier - reference) | admitted_late | 40 | +1.375 | [-0.200, +2.925] | 0.1062 | 23/12 |
| both together (cond-topk-hier - reference) (cond-topk-hier - reference) | cap_gain | 40 | -0.036 | [-0.088, +0.013] | 0.1759 | 16/21 |
| both together (cond-topk-hier - reference) (cond-topk-hier - reference) | cover_gain | 40 | -0.015 | [-0.051, +0.023] | 0.4620 | 15/14 |
| both together (cond-topk-hier - reference) (cond-topk-hier - reference) | cap_deep_gain | 40 | -0.068 | [-0.147, +0.007] | 0.0964 | 14/21 |
| both together (cond-topk-hier - reference) (cond-topk-hier - reference) | evals_total | 40 | -120985.100 | [-141721.800, -100259.000] | 0.0000 | 1/39 |
| blind pruning (topk - reference) (topk - reference) | late_reach | 40 | -6.605 | [-8.245, -5.105] | 0.0000 | 2/38 |
| blind pruning (topk - reference) (topk - reference) | peak | 40 | -7.800 | [-9.425, -6.275] | 0.0000 | 0/39 |
| blind pruning (topk - reference) (topk - reference) | drop | 40 | -0.850 | [-1.450, -0.225] | 0.0121 | 8/21 |
| blind pruning (topk - reference) (topk - reference) | zero_cycles | 40 | -0.725 | [-1.400, -0.225] | 0.0069 | 3/14 |
| blind pruning (topk - reference) (topk - reference) | cap | 40 | -0.286 | [-0.358, -0.217] | 0.0000 | 2/38 |
| blind pruning (topk - reference) (topk - reference) | cap_shallow | 40 | -0.329 | [-0.410, -0.247] | 0.0000 | 3/37 |
| blind pruning (topk - reference) (topk - reference) | cap_deep | 40 | -0.252 | [-0.335, -0.170] | 0.0000 | 0/29 |
| blind pruning (topk - reference) (topk - reference) | cover | 40 | -0.076 | [-0.119, -0.033] | 0.0016 | 8/25 |
| blind pruning (topk - reference) (topk - reference) | efficiency | 40 | -0.313 | [-0.398, -0.228] | 0.0000 | 5/35 |
| blind pruning (topk - reference) (topk - reference) | cap_big | 40 | -0.362 | [-0.443, -0.281] | 0.0000 | 2/37 |
| blind pruning (topk - reference) (topk - reference) | retention_20 | 40 | -0.042 | [-0.069, -0.016] | 0.0044 | 10/20 |
| blind pruning (topk - reference) (topk - reference) | admitted_late | 40 | -4.275 | [-5.975, -2.575] | 0.0001 | 9/31 |
| blind pruning (topk - reference) (topk - reference) | cap_gain | 40 | -0.030 | [-0.083, +0.025] | 0.3045 | 20/19 |
| blind pruning (topk - reference) (topk - reference) | cover_gain | 40 | +0.014 | [-0.022, +0.050] | 0.4822 | 19/12 |
| blind pruning (topk - reference) (topk - reference) | cap_deep_gain | 40 | -0.081 | [-0.153, -0.006] | 0.0398 | 10/22 |
| blind pruning (topk - reference) (topk - reference) | evals_total | 40 | +69703.075 | [+37094.000, +104645.650] | 0.0001 | 29/11 |
| a deeper search under pruning (cond-topk-deep - cond-topk) (cond-topk-deep - cond-topk) | late_reach | 39 | -0.641 | [-1.846, +0.472] | 0.3133 | 11/24 |
| a deeper search under pruning (cond-topk-deep - cond-topk) (cond-topk-deep - cond-topk) | peak | 39 | -1.000 | [-2.000, -0.103] | 0.0430 | 8/22 |
| a deeper search under pruning (cond-topk-deep - cond-topk) (cond-topk-deep - cond-topk) | drop | 39 | -0.718 | [-1.462, -0.026] | 0.0691 | 10/16 |
| a deeper search under pruning (cond-topk-deep - cond-topk) (cond-topk-deep - cond-topk) | zero_cycles | 39 | -0.333 | [-0.872, +0.077] | 0.2376 | 6/7 |
| a deeper search under pruning (cond-topk-deep - cond-topk) (cond-topk-deep - cond-topk) | cap | 39 | -0.012 | [-0.038, +0.017] | 0.4328 | 15/18 |
| a deeper search under pruning (cond-topk-deep - cond-topk) (cond-topk-deep - cond-topk) | cap_shallow | 39 | -0.001 | [-0.040, +0.035] | 1.0000 | 16/17 |
| a deeper search under pruning (cond-topk-deep - cond-topk) (cond-topk-deep - cond-topk) | cap_deep | 39 | -0.022 | [-0.069, +0.031] | 0.4289 | 12/16 |
| a deeper search under pruning (cond-topk-deep - cond-topk) (cond-topk-deep - cond-topk) | cover | 39 | +0.006 | [-0.014, +0.025] | 0.6127 | 13/9 |
| a deeper search under pruning (cond-topk-deep - cond-topk) (cond-topk-deep - cond-topk) | efficiency | 39 | +0.002 | [-0.037, +0.039] | 0.9124 | 19/15 |
| a deeper search under pruning (cond-topk-deep - cond-topk) (cond-topk-deep - cond-topk) | cap_big | 39 | -0.006 | [-0.034, +0.025] | 0.7214 | 12/18 |
| a deeper search under pruning (cond-topk-deep - cond-topk) (cond-topk-deep - cond-topk) | retention_20 | 39 | +0.034 | [+0.005, +0.063] | 0.0290 | 25/12 |
| a deeper search under pruning (cond-topk-deep - cond-topk) (cond-topk-deep - cond-topk) | admitted_late | 39 | +0.179 | [-1.128, +1.487] | 0.8218 | 17/16 |
| a deeper search under pruning (cond-topk-deep - cond-topk) (cond-topk-deep - cond-topk) | cap_gain | 39 | +0.026 | [-0.009, +0.060] | 0.1572 | 25/12 |
| a deeper search under pruning (cond-topk-deep - cond-topk) (cond-topk-deep - cond-topk) | cover_gain | 39 | +0.022 | [+0.001, +0.044] | 0.0726 | 17/6 |
| a deeper search under pruning (cond-topk-deep - cond-topk) (cond-topk-deep - cond-topk) | cap_deep_gain | 39 | +0.022 | [-0.040, +0.085] | 0.5068 | 19/15 |
| a deeper search under pruning (cond-topk-deep - cond-topk) (cond-topk-deep - cond-topk) | evals_total | 39 | +6551.615 | [-13992.026, +27708.231] | 0.5649 | 21/18 |
| MDL admission (mdl - reference) (mdl - reference) | late_reach | 40 | -1.255 | [-2.075, -0.440] | 0.0047 | 8/28 |
| MDL admission (mdl - reference) (mdl - reference) | peak | 40 | -0.850 | [-1.600, -0.150] | 0.0294 | 7/19 |
| MDL admission (mdl - reference) (mdl - reference) | drop | 40 | +0.375 | [-0.425, +1.250] | 0.4262 | 15/15 |
| MDL admission (mdl - reference) (mdl - reference) | zero_cycles | 40 | +0.000 | [-0.525, +0.525] | 1.0000 | 9/9 |
| MDL admission (mdl - reference) (mdl - reference) | cap | 40 | -0.004 | [-0.048, +0.039] | 0.8846 | 15/16 |
| MDL admission (mdl - reference) (mdl - reference) | cap_shallow | 40 | +0.021 | [-0.028, +0.071] | 0.4479 | 16/12 |
| MDL admission (mdl - reference) (mdl - reference) | cap_deep | 40 | -0.026 | [-0.084, +0.033] | 0.4157 | 8/15 |
| MDL admission (mdl - reference) (mdl - reference) | cover | 40 | +0.061 | [+0.032, +0.092] | 0.0000 | 23/4 |
| MDL admission (mdl - reference) (mdl - reference) | efficiency | 40 | -0.006 | [-0.057, +0.043] | 0.8050 | 16/18 |
| MDL admission (mdl - reference) (mdl - reference) | cap_big | 40 | +0.004 | [-0.038, +0.046] | 0.8595 | 17/17 |
| MDL admission (mdl - reference) (mdl - reference) | retention_20 | 40 | +0.024 | [-0.020, +0.070] | 0.3170 | 21/15 |
| MDL admission (mdl - reference) (mdl - reference) | admitted_late | 40 | +40.600 | [+30.875, +50.675] | 0.0000 | 39/1 |
| MDL admission (mdl - reference) (mdl - reference) | cap_gain | 40 | +0.034 | [-0.017, +0.086] | 0.2102 | 20/14 |
| MDL admission (mdl - reference) (mdl - reference) | cover_gain | 40 | -0.013 | [-0.045, +0.018] | 0.4351 | 14/21 |
| MDL admission (mdl - reference) (mdl - reference) | cap_deep_gain | 40 | +0.008 | [-0.058, +0.078] | 0.8444 | 13/13 |
| MDL admission (mdl - reference) (mdl - reference) | evals_total | 40 | +8211.525 | [-8185.625, +26370.550] | 0.3679 | 19/21 |
| MDL admission under pruning (cond-topk-mdl - cond-topk) (cond-topk-mdl - cond-topk) | late_reach | 40 | -1.345 | [-2.510, -0.275] | 0.0207 | 11/28 |
| MDL admission under pruning (cond-topk-mdl - cond-topk) (cond-topk-mdl - cond-topk) | peak | 40 | -1.225 | [-2.225, -0.300] | 0.0187 | 9/23 |
| MDL admission under pruning (cond-topk-mdl - cond-topk) (cond-topk-mdl - cond-topk) | drop | 40 | -0.025 | [-0.775, +0.700] | 1.0000 | 17/13 |
| MDL admission under pruning (cond-topk-mdl - cond-topk) (cond-topk-mdl - cond-topk) | zero_cycles | 40 | -0.225 | [-0.625, +0.125] | 0.3330 | 6/8 |
| MDL admission under pruning (cond-topk-mdl - cond-topk) (cond-topk-mdl - cond-topk) | cap | 40 | +0.001 | [-0.038, +0.043] | 0.9583 | 17/19 |
| MDL admission under pruning (cond-topk-mdl - cond-topk) (cond-topk-mdl - cond-topk) | cap_shallow | 40 | +0.006 | [-0.035, +0.050] | 0.8245 | 12/18 |
| MDL admission under pruning (cond-topk-mdl - cond-topk) (cond-topk-mdl - cond-topk) | cap_deep | 40 | -0.003 | [-0.052, +0.048] | 0.9410 | 16/17 |
| MDL admission under pruning (cond-topk-mdl - cond-topk) (cond-topk-mdl - cond-topk) | cover | 40 | +0.064 | [+0.035, +0.095] | 0.0001 | 22/1 |
| MDL admission under pruning (cond-topk-mdl - cond-topk) (cond-topk-mdl - cond-topk) | efficiency | 40 | -0.024 | [-0.064, +0.018] | 0.2593 | 11/22 |
| MDL admission under pruning (cond-topk-mdl - cond-topk) (cond-topk-mdl - cond-topk) | cap_big | 40 | +0.009 | [-0.028, +0.047] | 0.6785 | 19/18 |
| MDL admission under pruning (cond-topk-mdl - cond-topk) (cond-topk-mdl - cond-topk) | retention_20 | 40 | +0.018 | [-0.021, +0.055] | 0.3704 | 25/12 |
| MDL admission under pruning (cond-topk-mdl - cond-topk) (cond-topk-mdl - cond-topk) | admitted_late | 40 | +56.800 | [+43.625, +70.300] | 0.0000 | 40/0 |
| MDL admission under pruning (cond-topk-mdl - cond-topk) (cond-topk-mdl - cond-topk) | cap_gain | 40 | +0.041 | [-0.000, +0.083] | 0.0639 | 26/14 |
| MDL admission under pruning (cond-topk-mdl - cond-topk) (cond-topk-mdl - cond-topk) | cover_gain | 40 | +0.014 | [-0.020, +0.053] | 0.4841 | 15/12 |
| MDL admission under pruning (cond-topk-mdl - cond-topk) (cond-topk-mdl - cond-topk) | cap_deep_gain | 40 | +0.065 | [+0.008, +0.121] | 0.0352 | 25/12 |
| MDL admission under pruning (cond-topk-mdl - cond-topk) (cond-topk-mdl - cond-topk) | evals_total | 40 | +42039.175 | [+24056.950, +60505.550] | 0.0001 | 32/8 |

## Over time, on the world as it is at each snapshot: training reach, deployed reach, deployed pass rate (all, shallow, deep), library cover, and the policy's mass on macros

**reference**

| cycle | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train_reach | 3.67 | 5.31 | 6.12 | 6.55 | 7.10 | 7.41 | 7.75 | 8.22 |
| deployed_reach | 3.70 | 5.20 | 4.85 | 5.20 | 4.75 | 4.15 | 4.85 | 4.90 |
| cap | 0.21 | 0.33 | 0.36 | 0.35 | 0.35 | 0.33 | 0.36 | 0.37 |
| cap_shallow | 0.45 | 0.61 | 0.61 | 0.60 | 0.56 | 0.55 | 0.57 | 0.57 |
| cap_deep | 0.01 | 0.10 | 0.16 | 0.15 | 0.18 | 0.16 | 0.19 | 0.20 |
| cover | 0.32 | 0.40 | 0.41 | 0.39 | 0.40 | 0.40 | 0.40 | 0.41 |
| macro_mass | 0.06 | 0.27 | 0.37 | 0.43 | 0.47 | 0.51 | 0.53 | 0.56 |
| macro_share_all | 0.06 | 0.25 | 0.33 | 0.39 | 0.42 | 0.45 | 0.48 | 0.50 |
| sealed | 0.44 | 0.76 | 0.71 | 0.67 | 0.66 | 0.64 | 0.66 | 0.67 |
| solved | 20.44 | 16.48 | 13.90 | 13.02 | 12.96 | 12.42 | 12.33 | 12.57 |
| library | 2.01 | 6.75 | 9.76 | 12.35 | 14.60 | 16.88 | 19.07 | 21.23 |

**recency**

| cycle | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train_reach | 3.85 | 5.85 | 6.97 | 7.58 | 7.80 | 8.00 | 7.97 | 7.92 |
| deployed_reach | 3.55 | 3.75 | 3.85 | 2.75 | 2.55 | 2.35 | 2.55 | 3.35 |
| cap | 0.23 | 0.33 | 0.33 | 0.31 | 0.34 | 0.30 | 0.30 | 0.34 |
| cap_shallow | 0.48 | 0.55 | 0.53 | 0.53 | 0.48 | 0.44 | 0.47 | 0.50 |
| cap_deep | 0.02 | 0.15 | 0.16 | 0.14 | 0.22 | 0.18 | 0.17 | 0.22 |
| cover | 0.33 | 0.43 | 0.43 | 0.41 | 0.39 | 0.40 | 0.40 | 0.40 |
| macro_mass | 0.20 | 0.50 | 0.52 | 0.59 | 0.62 | 0.62 | 0.61 | 0.61 |
| macro_share_all | 0.06 | 0.26 | 0.34 | 0.41 | 0.44 | 0.47 | 0.49 | 0.51 |
| sealed | 0.43 | 0.69 | 0.60 | 0.58 | 0.52 | 0.50 | 0.53 | 0.53 |
| solved | 20.80 | 17.00 | 14.34 | 13.04 | 11.45 | 12.23 | 11.63 | 11.73 |
| library | 1.95 | 6.62 | 9.47 | 11.82 | 13.62 | 15.43 | 17.55 | 19.35 |

**fresh**

| cycle | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train_reach | 3.62 | 5.28 | 5.90 | 6.20 | 6.25 | 6.53 | 6.50 | 7.67 |
| deployed_reach | 3.50 | 5.20 | 5.75 | 6.00 | 5.20 | 4.85 | 5.65 | 6.55 |
| cap | 0.20 | 0.33 | 0.37 | 0.39 | 0.39 | 0.41 | 0.41 | 0.43 |
| cap_shallow | 0.44 | 0.60 | 0.64 | 0.68 | 0.61 | 0.63 | 0.65 | 0.67 |
| cap_deep | 0.01 | 0.12 | 0.15 | 0.16 | 0.20 | 0.22 | 0.21 | 0.22 |
| cover | 0.31 | 0.40 | 0.42 | 0.42 | 0.42 | 0.41 | 0.42 | 0.45 |
| macro_mass | 0.03 | 0.22 | 0.33 | 0.39 | 0.43 | 0.46 | 0.48 | 0.51 |
| macro_share_all | 0.03 | 0.19 | 0.28 | 0.34 | 0.37 | 0.40 | 0.43 | 0.46 |
| sealed | 0.42 | 0.75 | 0.74 | 0.75 | 0.73 | 0.71 | 0.75 | 0.76 |
| solved | 21.22 | 18.03 | 17.05 | 16.05 | 15.81 | 16.42 | 15.82 | 16.15 |
| library | 1.32 | 5.65 | 8.60 | 11.30 | 13.38 | 16.15 | 18.25 | 20.32 |

**world-slow**

| cycle | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train_reach | 3.50 | 5.42 | 6.58 | 8.12 | 8.72 | 9.00 | 9.32 | 9.30 |
| deployed_reach | 3.60 | 5.30 | 6.10 | 6.45 | 5.05 | 5.05 | 5.35 | 5.40 |
| cap | 0.21 | 0.34 | 0.39 | 0.43 | 0.39 | 0.39 | 0.40 | 0.39 |
| cap_shallow | 0.45 | 0.61 | 0.63 | 0.61 | 0.58 | 0.61 | 0.63 | 0.60 |
| cap_deep | 0.01 | 0.11 | 0.20 | 0.28 | 0.22 | 0.21 | 0.22 | 0.21 |
| cover | 0.33 | 0.38 | 0.40 | 0.41 | 0.42 | 0.42 | 0.41 | 0.42 |
| macro_mass | 0.08 | 0.31 | 0.41 | 0.47 | 0.51 | 0.54 | 0.57 | 0.59 |
| macro_share_all | 0.06 | 0.26 | 0.36 | 0.42 | 0.46 | 0.48 | 0.51 | 0.53 |
| sealed | 0.42 | 0.74 | 0.75 | 0.75 | 0.68 | 0.68 | 0.70 | 0.71 |
| solved | 20.15 | 16.55 | 15.33 | 15.05 | 13.25 | 12.30 | 12.18 | 11.62 |
| library | 2.42 | 7.00 | 10.72 | 12.97 | 15.03 | 17.02 | 18.55 | 19.88 |

**decay-100**

| cycle | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train_reach | 3.77 | 5.92 | 6.85 | 7.38 | 8.03 | 8.45 | 8.30 | 9.32 |
| deployed_reach | 3.75 | 5.75 | 5.40 | 5.85 | 4.60 | 3.35 | 3.95 | 4.25 |
| cap | 0.23 | 0.36 | 0.39 | 0.40 | 0.40 | 0.37 | 0.37 | 0.41 |
| cap_shallow | 0.48 | 0.63 | 0.64 | 0.66 | 0.57 | 0.53 | 0.55 | 0.57 |
| cap_deep | 0.02 | 0.15 | 0.19 | 0.20 | 0.26 | 0.23 | 0.23 | 0.27 |
| cover | 0.33 | 0.43 | 0.44 | 0.42 | 0.41 | 0.41 | 0.40 | 0.43 |
| macro_mass | 0.09 | 0.36 | 0.47 | 0.56 | 0.61 | 0.65 | 0.67 | 0.71 |
| macro_share_all | 0.05 | 0.25 | 0.34 | 0.39 | 0.43 | 0.45 | 0.48 | 0.51 |
| sealed | 0.43 | 0.77 | 0.72 | 0.70 | 0.66 | 0.60 | 0.61 | 0.64 |
| solved | 20.65 | 17.32 | 14.04 | 13.57 | 12.71 | 12.23 | 12.08 | 13.43 |
| library | 2.20 | 7.15 | 10.40 | 13.18 | 15.40 | 17.55 | 19.65 | 21.48 |


The reference's pass rate (rows: the system at cycle t; columns: the world of cycle a):

| t \ a | 10 | 20 | 30 | 40 |
| --- | --- | --- | --- | --- |
| 10 | 0.33 | 0.26 | 0.23 | 0.26 |
| 20 | 0.41 | 0.35 | 0.28 | 0.29 |
| 30 | 0.43 | 0.39 | 0.33 | 0.32 |
| 40 | 0.44 | 0.40 | 0.39 | 0.37 |

The reference's system of cycle 20 on its own world, by task depth: pass rate / share written in <= 4 symbols / mean fewest symbols that write the task:

| depth | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pass | 0.91 | 0.62 | 0.48 | 0.39 | 0.28 | 0.20 | 0.12 | 0.08 | 0.07 |
| covered | 1.00 | 1.00 | 0.73 | 0.44 | 0.20 | 0.10 | 0.06 | 0.02 | 0.00 |
| symbols | 1.7 | 2.4 | 3.4 | 4.7 | 6.2 | 7.7 | 9.1 | 10.5 | 13.5 |

The reference's system of cycle 40 on its own world, by task depth: pass rate / share written in <= 4 symbols / mean fewest symbols that write the task:

| depth | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pass | 0.85 | 0.62 | 0.45 | 0.37 | 0.30 | 0.25 | 0.21 | 0.16 | 0.07 |
| covered | 1.00 | 1.00 | 0.74 | 0.55 | 0.23 | 0.10 | 0.04 | 0.01 | 0.01 |
| symbols | 1.6 | 2.3 | 3.4 | 4.6 | 6.1 | 7.5 | 8.8 | 10.4 | 13.2 |

## Across the reference's seeds (associations, not causes)

| x | y | n | r | question |
| --- | --- | --- | --- | --- |
| macro_mass_t40 | cap_shallow_t40 | 80 | 0.29 | the more of the policy's start mass is on macros, the fewer shallow tasks pass? |
| macro_mass_t40 | late_sealed | 80 | 0.03 | ... and the fewer held-out depth 2-5 tasks pass? |
| cover_t40 | cap_deep_t40 | 80 | 0.08 | the more tasks the library writes in <= 4 symbols, the more deep tasks pass? |
| cover_t40 | cap_t40 | 80 | 0.18 | ... and the more tasks pass overall? |
| library_t40 | cover_t40 | 80 | 0.23 | the bigger the library, the more it covers? |
| admitted_late | late_reach | 80 | 0.01 | macros admitted after cycle 20 vs late reach |
| zero_cycles | late_reach | 80 | -0.09 | cycles with nothing certified vs late reach |
| peak | drop | 80 | 0.30 | the higher the peak, the bigger the fall? |
