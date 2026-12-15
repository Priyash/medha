# ReST (Gulcehre et al. 2023) digest

Note: restEM_ML.txt is the ORIGINAL ReST (Grow/Improve, translation), not ReST-EM. Skipped: references 593-866. Per-step curves exist only as plots (:293, :344).

## 1. What was done
- Grow: sample N outputs per source from the current policy, score with a reward model (:179-188). Improve: fine-tune on samples with reward above tau (:190-196).
- Several Improve steps per Grow on the same fixed dataset, thresholds rising, each step starting from the previous policy at a lower learning rate (:216-220).
- Gold data D stays in the mixture so policies "do not diverge" (:167-168).
- Testbed: translation (IWSLT14, WMT20, internal), learned Metric X reward, not an exact verifier (:305).
- Losses compared: plain NLL ("BC"), GOLD, BVMPO, offline actor-critic (:320-322).

## 2. Numbers that matter
- Thresholds [0, 0.7, 0.8, 0.9, 0.95, 0.99] on a 0-1 reward, tau1 above mean reward (:349, :382-383). Improve steps: 5 IWSLT, 4 WMT, 2 Web (:351-352); best count is dataset-dependent (:297).
- Samples per source per Grow: 100 / 25 / 1000 (:974-978); temperature 0.8 (:925). Each Improve: 500,000 SGD steps, keep best held-out-reward checkpoint (:934-935).
- Table 1 (:393-398), IWSLT: BC 70.9; G=1,I=0 71.9; G=1,I=4 77.8; G=2,I=3 83.1; PPO 71.6. A second Grow adds +5.3 (:363-364); on Web Domain +0.8 (:345).
- BC loss beat all offline-RL losses (:377-378, :1077-1078).
- Per-source percentile filter saturates after p=90 (:1116-1118); a max/mean interpolation schedule performs similarly (:1126-1128).
- Best-of-N: ReST with N<10 matches BC at N=200 (:408-409).

## 3. Failures and failure modes
- Reward-model overfitting: reward gain and human-rating gain rank methods differently (:441-443). The reward model generalises worse as the policy drifts, with more Grow and Improve steps (:452-454). Human evaluation favoured ONE Grow although reward kept rising (:559-561).
- BC "can overfit to the reward model" (:567). B-VMPO with a value function and KL did best on human scores (:458-459).
- Reward model exploitable: repeating a sentence sometimes raised the reward (:1002-1004).
- PPO lost about 8 BLEU, read as hacking; ReST did not (:426-429).
- Q-learning and decision-transformer variants gave no gain (:900-908).
- Reward rose at every Improve step on all three datasets (:353-354), so no stall was seen in 2-5 steps; the only stopping evidence is the human result above.

## 4. What they do that we do not
- Thresholds that rise within one fixed dataset (quality curriculum).
- One Grow reused across many Improve steps (:222-224).
- Gold data mixed into every update (:167-168).
- Per-source thresholds so hard sources keep data (:1086-1088).
- Held-out-reward checkpoint selection per step (:935); unit tests for the reward model (:998-1000).

## 5. Stated limits and weak support
- Needs a reward model that generalises; Grow explores poorly (:570); deterministic task (:572-573).
- Weak: one domain, small from-scratch transformers, no LLM. Gains are on a learned reward.
- "Reward-model generalisation is an independent issue" is asserted, not tested (:455-458).
- Held-out means unseen sentences from the same distribution (:303-304); no unseen-task-type test.
- Online-RL comparison is one PPO setup.

## 6. Testable implications
1. Same recall risk as our expert-iteration learner: NLL on filtered samples, and BC beat RL losses (:377). Check: log pass rate on the 30 uncovered tasks each iteration. Flat while training pass rate climbs means the recall trap.
2. Rising thresholds become pass-rate bands under an exact verifier. Check: from existing 8x8 groups, count the share with 1-7 of 8 correct (all-correct and none-correct groups carry no GRPO gradient).
3. Scorer overfitting grows with iterations (:452-454); self-proposed tasks may drift easy. Check: a frozen probe set, compared every 25 updates against the proposer's own pass rate. Own rate rising with the probe flat means drift.
