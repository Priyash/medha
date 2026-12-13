# Growth on a fixed world, cycles 40 -> 60 (g1) and 60 -> 80 (g2)

Worlds of cycles 20 and 40, averaged. Mean over seeds [95% bootstrap CI]. L = g1 + g2, A = g2 - g1.

| arm | seeds | g1 | g2 | L | A | cap at 80 | cap 80 - cap 40 |
|---|---|---|---|---|---|---|---|
| cond-topk-mdl-cap256 | 40 | +0.007 [-0.009, +0.024] | +0.000 [-0.009, +0.011] | +0.007 [-0.013, +0.027] | -0.007 [-0.026, +0.012] | 0.412 | -0.051 [-0.111, +0.008] |
| cond-topk | 40 | +0.028 [+0.003, +0.052] | -0.003 [-0.021, +0.016] | +0.024 [+0.001, +0.048] | -0.031 [-0.065, +0.007] | 0.470 | -0.012 [-0.078, +0.054] |
| cond-topk-mdl | 40 | +0.021 [+0.003, +0.039] | +0.023 [+0.006, +0.041] | +0.044 [+0.023, +0.066] | +0.002 [-0.026, +0.031] | 0.435 | -0.035 [-0.100, +0.030] |
| reference | 40 | +0.029 [+0.013, +0.048] | +0.005 [-0.004, +0.015] | +0.034 [+0.014, +0.059] | -0.024 [-0.042, -0.007] | 0.369 | -0.010 [-0.074, +0.055] |

## Paired difference from the reference (same seeds)

| arm | g2 | L | A | cap at 80 |
|---|---|---|---|---|
| cond-topk-mdl-cap256 | -0.004 [-0.018, +0.008] | -0.026 [-0.060, +0.002], 18/21 | +0.018 [-0.007, +0.041] | +0.044 [-0.001, +0.086], p 0.062, 22/14 |
| cond-topk | -0.008 [-0.030, +0.014] | -0.009 [-0.044, +0.023], 20/18 | -0.007 [-0.047, +0.039] | +0.101 [+0.062, +0.144], p 0.000, 31/6 |
| cond-topk-mdl | +0.018 [-0.001, +0.038] | +0.011 [-0.022, +0.037], 24/16 | +0.026 [-0.008, +0.061] | +0.066 [+0.021, +0.110], p 0.006, 29/9 |

## The pre-registered readings

- cond-topk-mdl-cap256: g1 > 0: does not hold
- cond-topk-mdl-cap256: g2 > 0: does not hold
- cond-topk-mdl-cap256: speeding up (A > 0): does not hold
- cond-topk: g1 > 0: HOLDS
- cond-topk: g2 > 0: does not hold
- cond-topk: speeding up (A > 0): does not hold
- cond-topk-mdl: g1 > 0: HOLDS
- cond-topk-mdl: g2 > 0: HOLDS
- cond-topk-mdl: speeding up (A > 0): does not hold
- reference: g1 > 0: HOLDS
- reference: g2 > 0: does not hold
- reference: speeding up (A > 0): does not hold
- H3: cond-topk-mdl's L exceeds the reference's by >= 0.03: does not hold
- H4: cond-topk's lift on the moving world persists (>= 0.05): HOLDS

## The library cap: cond-topk-mdl-cap256 minus cond-topk-mdl (40 seeds, exploratory)

- library at cycle 80: 158.6 against 63.4; over 64 in 95% of seeds
- deployed pass on the moving world at cycle 80: -0.023 [-0.049, +0.002]
- g2 -0.023 [-0.045, -0.002]; L -0.037 [-0.060, -0.016]; A -0.009 [-0.037, +0.019]
- evaluations: +43k [+28k, +59k]

- K1: the cap is lifted (library > 64 in >= 90% of seeds, >= 100 on average): HOLDS
- K2: the level on the moving world is within +-0.05 of the capped arm's: HOLDS
- K3: L does not exceed the capped arm's by >= 0.03: HOLDS
- K4: more evaluations than the capped arm: HOLDS
