# Replication at 20 seeds (GitHub Actions, `sims.yml`, run 46595483828)

The raw results are on the `sim-results` branch. Every verdict from the 5–10-seed runs holds.

| Experiment | Key number at 20 seeds (95% CI) | Verdict |
|---|---|---|
| Absorption: amp1 / amp2 vs mining vs abduction | amp1 and amp2 reach the 12-generation horizon. Mining reaches 10. Abduction costs 7.4× amp2 for the same horizon. | Reach survives; abduction **falsified** |
| Schema-consistency routing vs random routing | combined score +0.059 [+0.041, +0.075] (worse) | **falsified** |
| Self-distilled search policy vs uniform, equal budget | **+0.120 [+0.040, +0.205]** at budget 150; **+0.115 [+0.036, +0.210]** at budget 600 | **survives** (now both CIs exclude 0) |
| LTS-loss policy vs counted policy | −0.043 [−0.087, −0.005] at 150; −0.012 [−0.036, +0.008] at 600 | **falsified** |
| Library-built subgoals vs policy, deep tasks | −0.024 [−0.054, −0.004] at 600 | **falsified** |
| Sequential + LORD gates vs per-round sealed A/B | LORD adopts about nothing. Greedy gates adopt 12 harmful and 75 useless updates. Per-round adopts 0.05 harmful. | **falsified**; Medha's gate kept |
| Consensus + LTT vs first fit (150 calibration tasks) | false accepts 12.7% → 5.4%, but the bound breaks in 25.5% of generation-seeds; share −0.135 [−0.221, −0.069] | **falsified** |

Scorecard: **8 leads tested, 2 survive** (reach, and the self-distilled search policy). Both are now integrated in the CAC loop as the search channel (`run_cac.py --all-leads`).
