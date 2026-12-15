# DeepSeek-R1 digest (L = deepseek_ML.txt line)

## 1. What was done
- R1-Zero: GRPO straight on DeepSeek-V3-Base (671B MoE), no SFT; reward = exact-answer correctness plus format (L53, L208-215, L662-666).
- AIME24 pass@1 went 15.6% to 77.9% (L232); thinking grew longer with reflection (L274-281).
- R1: cold-start SFT, RL, 800k rejection-sampled SFT, second RL stage (L331-338, L1424-1435).
- Distillation by SFT on 800k R1 samples beat RL on a 32B base (L3660, L3732-3741).

## 2. Numbers that matter
- GRPO: advantage = (r - group mean)/group std; KL k3 estimator in the loss; no value model (L101-122, L823).
- Zero: lr 3e-6, KL 0.001, temp 1, G=16, 32 questions = 512 outputs per step (L123-128). A step is one policy update. Rollouts of 8,192 outputs are split into 16 minibatches, one inner epoch (L128-130).
- Reference replaced by latest policy every 400 of 10,400 steps, about 1.6 epochs (L126-128).
- Max length 32,768, then 65,536 after step 8.2k, with a jump in score and length (L124-126).
- Clip eps = 10, called crucial: lower truncates gradients, higher is unstable (L398, L415-417).
- Length growth appears only in Fig 1b; text says "hundreds to thousands" of tokens (L274). Reflective words rose 5-7x (L2134). "Wait" spiked after step 8000 (L2137-2139).
- Compute: 64x8 H800, about 198 h, 101K GPU-hours, $202K (L1966, L2027-2028).
- Stage 2: temp 0.7, 1,700 steps, preference reward only in the last 400 (L435-440).
- Accuracy and format rewards have equal weight (L215); math reward is 0/1 (L997-998).
- Cold-start Dev1 lowered AIME to 59.0 from Zero's 77.9 (L481).
- Distilled 32B reaches AIME 72.6 vs Zero-32B 47.0 (L3714-3715).

## 3. Failures and failure modes
- 7B dense and 16B MoE bases showed no AIME gain; long outputs became repetitive (L3758-3764).
- PRM abandoned: steps are ill-defined, step labels are hard, hacking follows (L3803-3814).
- MCTS with a learned value model abandoned: huge token search space, value model hard to train (L3828-3839).
- Neural reward models avoided for reasoning because of hacking (L215-219). With the helpful RM, reward rose while Codeforces pass@1 fell (L1975-2018).
- Language mixing in Zero; the LC reward fixed it at a slight coding cost (L2032-2036).
- PPO is sensitive to GAE lambda: 0.95 is much worse than GRPO, 1.0 is close (L838-843).

## 4. What they do that we do not
- G=16 and 512 samples per update, versus our 8 and 64.
- 10,400 updates versus our 250.
- A huge pretrained base, with rollouts up to 32K tokens.
- Reference refresh and a very large clip eps.
- Curated human-sourced problems with rule verifiers (L982-1046); ours are self-proposed.
- A rejection-sampling SFT stage (L1416-1425).

## 5. Stated limits and weak support
- Needs a high-capacity base (L3770-3774) and a reliable reward (L574-583).
- No ablation of G, KL, lr or refresh; the clip and PPO-vs-GRPO findings are qualitative only.
- The aha moment is a word count plus one anecdote (L2129-2143).
- Zero vs distillation is one 32B comparison, not compute-matched (L3730-3741).

## 6. Testable implications
1. Signal density. At G=8 many groups may be all-correct or all-wrong (zero advantage); the paper never tested small G. Cheapest check: from existing rollout logs, compute the share of groups with reward std = 0 per update. If it is high, filter tasks to intermediate pass rates or raise G.
2. SFT baseline. SFT on verified samples beat Zero-RL at 32B (L3714-3715). Cheapest check: plain SFT on the already-collected verified self-samples at equal budget, compared with the GRPO adapter on list_functions.
3. Hacking monitor. Hacking shows as training reward rising while held-out score falls (L2017). Cheapest check: evaluate list_functions at updates 0, 125 and 250 and plot it against training reward.

Skipped: authors L599-656, prompts and SFT examples L1126-1379 and L1470-1900, benchmark tables and safety L2287-3165, figures L3200-3560, listings and references L3935-4905.
