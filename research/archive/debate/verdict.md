# Verdict (judge, 15 Dec 2026)

## 1. VERIFY
1. **E1 MDE +2.4 (paired SD 0.16): holds, barely.** I simulated plausible per-task rates (10-25% of list_functions reachable, world tasks Beta). The paired SD is 0.15-0.19, so the MDE is 2.2-2.8 points and power at +1 is about 0.2. The assumption is sound but the rule is not: a +1 to +2.5 true gain lands in "stop" about 80% of the time, so "gain < +1: drop" is not a safe drop. The sim evidence (tree .501 < pass@8 .539) already predicts repair <= resample.
2. **A2 gating E3: does not hold.** The tail threshold is 0.40 and the U(0,L) control scores about 0.50 by construction, so the real hurdle is the "beats control by 0.05" clause. A2 is descriptive and does not predict E3. The verifier's toy gave downweighting negatives only +0.008 ("neghalf"), and KL is 2e-5. E3 is expected to land at "all within 1".
3. **E1b read from E1's resample arm: free but weak.** Fits need only logs. But list_functions pass@8 is 0.06-0.10, so I expect 250-300 fits, not ~500. Clustered by task, CI half-width is 0.08-0.10 against bands 0.15 wide. It also measures benchmark tasks, not proposer tasks.

Unbudgeted: the per-sample re-judge (k=16 x 250 x about 9 adapters) costs GPU time that the 18 h does not include.

## 2. RANKING (info per GPU-h / falsifiability / misleading risk / cost; each 0-5)
| item | scores | call |
|---|---|---|
| A1 flat share | 5/5/1/0 | GO |
| A2 failed tail | 2/3/3/0 | GO, descriptive only, not a gate |
| A3 proposals | 4/4/1/0 | GO |
| A4 reward vs held-out | 4/4/2/0 | GO |
| E1 repair vs resample | 2/4/3/1 | WAIT-FOR-SEED-1 (spare Colab only) |
| E1b | 1/3/4/0 | WAIT-FOR-SEED-1 (rides on E1) |
| E3 | 1/2/4/2 | KILL |
| Registered study | 3/5/2/5 | GO |

## 3. SCHEDULE
- D1: launch the seed-1 world arm (8.4 h); write A1/A3/A4 and debug them on canary logs.
- D2-3: run A1/A3/A4 live; launch the seed-1 anchored arm at once.
- D4: decide from A1 (flat >= 0.70 means starved: say so, do not spend more).
- D4-5: per-sample re-judge of the seed-1 adapters; keep about 1 h for retry.
- D5-7: request a Colab A100 for seeds 2-3 (4 arms = 68 of 70 units, no slack).
- Next quota: seed 2 on Kaggle.

## 4. HONEST ODDS
(a) **5%.** It needs 3 seeds (about 50 GPU h, three weeks of Kaggle or four A100 grants), then H2 with pass@4 power of 0.1-0.2 and flat groups.
(b) **40%.** Per-sample k=16 is sensitive, but KL is tiny and most of the signal is probably format or sharpening.
(c) **2%.**

## 5. BIGGEST UNNAMED RISK
A hollow positive. The sensitive re-judge makes H4 (and "any improvement") likely to fire on gains from answer format, EOS or sharpening. Those gains are shared by the world arm and come from the T=1.0 training versus T=0.8 judging mismatch. Together with E1, E3 and A4 repeatedly reading the same 250 functions as a dev set, an effect that is not self-evolution could be promoted as "improvement". Report H2 and a world-arm re-judge first, and never gate on list_functions.
