| Arm | Seeds | Cost slope beta | beta 95% CI (per seed) | Final sealed solve rate | Reuse of library | Total tokens | Library | Elasticity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cac | 1 | -1.062 | [-1.48, -0.60] | 0.750 | 0.000 | 1798413.000 | 0.000 | n/a |
| exemplars | 1 | -1.070 | [-1.50, -0.59] | 0.750 | 0.000 | 2259159.000 | 0.000 | n/a |
| matched | 1 | -1.024 | [-1.46, -0.54] | 0.750 | 0.000 | 1796915.000 | 0.000 | n/a |

- H1 (beta_cac < 0 with CI below 0 in every seed, and beta_cac < beta_exemplars): beta_cac = -1.062, beta_exemplars = -1.070 -> NOT supported
- Compute-matched control: mean sealed solve rate cac 0.671 vs matched 0.671 -> library does NOT beat equal compute
- Reuse audit: 0.0% of solved sealed tasks call an admitted helper (FAILS the pre-registered 5% floor)

## Unbounded so far?

C1: verified information per cycle V_t ~ t^a is not summable (needs a > -1, CI-backed). C3: no sealed drop beyond noise. C4: returns r > 0 (r = elasticity of sealed score with respect to cumulative verified information). Reach: deepest depth mastered without gaps.

| Arm | Seed | C1 a [CI] | C1 | C3 drops | C4 r [CI] | C4 | Unbounded so far | Reach final / max | Reach late slope [CI] | Still rising | At ceiling |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cac | 0 | -0.026 [-0.052, +0.020] | pass | 0 | +0.348 [+0.044, +0.486] | pass | yes | 6 / 6 | +0.103 [+0.000, +0.186] | no | no |
| exemplars | 0 | +0.019 [-0.011, +0.044] | pass | 1 | +0.437 [+0.035, +0.647] | pass | no | 5 / 5 | +0.036 [-0.289, +0.267] | no | no |
| matched | 0 | -0.026 [-0.052, +0.020] | pass | 0 | +0.348 [+0.044, +0.486] | pass | yes | 6 / 6 | +0.103 [+0.000, +0.186] | no | no |

- cac: unbounded so far in 1/1 seeds; reach still rising in 0/1
- exemplars: unbounded so far in 0/1 seeds; reach still rising in 0/1
- matched: unbounded so far in 1/1 seeds; reach still rising in 0/1
- A growth claim needs the compounding arm (cac) to be unbounded-so-far and still rising where the compute-matched arm is not, in every seed. Nothing here can show growth beyond the cycles run.
