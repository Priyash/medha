# The four surviving leads in the real loop (paired by seed; primary metric late reach)

| arm | seeds | late reach | AUC reach | max reach | late sealed | search evals | unbounded so far |
| --- | --- | --- | --- | --- | --- | --- | --- |
| amp-2x-budget | 60 | 8.38 | 6.41 | 10.7 | 0.74 | 17,189,664 | 1/60 |
| amp-matched-budget | 60 | 7.55 | 5.99 | 10.0 | 0.70 | 14,060,207 | 1/60 |
| no-amplification | 60 | 6.06 | 5.22 | 8.6 | 0.64 | 9,625,471 | 1/60 |
| no-knowledge | 60 | 3.71 | 3.40 | 4.0 | 0.60 | 15,824,731 | 0/60 |
| no-policy | 60 | 6.06 | 4.98 | 8.4 | 0.60 | 16,555,525 | 3/60 |
| none | 60 | 2.02 | 1.99 | 2.0 | 0.25 | 15,232,279 | 0/60 |
| recency | 60 | 7.23 | 6.18 | 10.4 | 0.53 | 14,823,101 | 0/60 |
| reference | 60 | 8.44 | 6.58 | 11.0 | 0.66 | 14,038,004 | 0/60 |

| lead | n | mean difference | 95% CI | p (Holm) | wins/losses | verdict |
| --- | --- | --- | --- | --- | --- | --- |
| knowledge | 60 | +4.73 | [+3.65, +5.85] | 0.0002 | 56/4 | **SIGNIFICANT** |
| policy | 60 | +2.38 | [+1.44, +3.35] | 0.0002 | 37/18 | **SIGNIFICANT** |
| amplification | 60 | +2.38 | [+1.59, +3.22] | 0.0002 | 50/9 | **not significant (does not beat 2x budget everywhere)** |
| recency | 60 | -1.21 | [-2.19, -0.32] | 0.0128 | 20/32 | **not significant** |
| amplification vs its compute control | 60 | +0.06 | [-0.39, +0.52] | 0.8217 (raw) | 23/23 | |
| amplification vs matched compute (exploratory) | 60 | +0.89 | [+0.22, +1.66] | 0.0127 (raw) | 36/19 | |
| all three (reference - none) | 60 | +6.42 | [+5.27, +7.58] | 0.0000 (raw) | 60/0 | |
