| Arm | Seeds | Cost slope beta | beta 95% CI (per seed) | Final sealed solve rate | Reuse of library | Total tokens | Library | Elasticity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cac | 1 | -1.421 | [-2.26, -0.62] | 0.750 | 0.703 | 3833807.000 | 13.000 | -5.163 |

- Reuse audit: 70.3% of solved sealed tasks call an admitted helper (passes the pre-registered 5% floor)

## Unbounded so far?

C1: verified information per cycle V_t ~ t^a is not summable (needs a > -1, CI-backed). C3: no sealed drop beyond noise. C4: returns r > 0 (r = elasticity of sealed score with respect to cumulative verified information). Reach: deepest depth mastered without gaps.

| Arm | Seed | C1 a [CI] | C1 | C3 drops | C4 r [CI] | C4 | Unbounded so far | Reach final / max | Reach late slope [CI] | Still rising | At ceiling |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cac | 0 | -0.654 [-1.000, -0.392] | fail | 0 | -0.013 [-0.140, +0.227] | fail | no | 6 / 7 | +0.000 [-0.562, +0.500] | no | no |

- cac: unbounded so far in 0/1 seeds; reach still rising in 0/1
- A growth claim needs the compounding arm (cac) to be unbounded-so-far and still rising where the compute-matched arm is not, in every seed. Nothing here can show growth beyond the cycles run.
