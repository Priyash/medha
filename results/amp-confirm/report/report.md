# Amplification at matched compute: the pre-registered confirmation on fresh seeds

| arm | seeds | late reach | AUC reach | max reach | late sealed | search evals | unbounded so far |
| --- | --- | --- | --- | --- | --- | --- | --- |
| amp-matched-budget | 120 | 7.31 | 5.88 | 9.9 | 0.71 | 14,310,069 | 1/120 |
| reference | 120 | 7.48 | 6.04 | 10.1 | 0.67 | 14,256,204 | 1/120 |

| test | n | seeds | mean difference | 95% CI | p | wins/losses | evaluations | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reference - amp-matched-budget (late reach) | 120 | 60-179 | +0.17 | [-0.19, +0.55] | 0.3769 | 55/44 | 14,310,069 vs 14,256,204 (+0.4%) | **not confirmed** |
