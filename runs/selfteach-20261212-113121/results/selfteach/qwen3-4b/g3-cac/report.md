| Arm | Seeds | Cost slope beta | beta 95% CI (per seed) | Final sealed solve rate | Reuse of library | Total tokens | Library | Elasticity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cac | 1 | -1.447 | [-2.28, -0.70] | 0.667 | 0.670 | 2175727.000 | 5.000 | 5.038 |

- Reuse audit: 67.0% of solved sealed tasks call an admitted helper (passes the pre-registered 5% floor)

## Unbounded so far?

C1: verified information per cycle V_t ~ t^a is not summable (needs a > -1, CI-backed). C3: no sealed drop beyond noise. C4: returns r > 0 (r = elasticity of sealed score with respect to cumulative verified information). Reach: deepest depth mastered without gaps.

| Arm | Seed | C1 a [CI] | C1 | C3 drops | C4 r [CI] | C4 | Unbounded so far | Reach final / max | Reach late slope [CI] | Still rising | At ceiling |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cac | 0 | -0.206 [-0.687, +0.261] | pass | 0 | +0.141 [-0.181, +0.938] | fail | no | 6 / 7 | +0.300 [-0.562, +1.000] | no | no |

- cac: unbounded so far in 0/1 seeds; reach still rising in 0/1
- A growth claim needs the compounding arm (cac) to be unbounded-so-far and still rising where the compute-matched arm is not, in every seed. Nothing here can show growth beyond the cycles run.
