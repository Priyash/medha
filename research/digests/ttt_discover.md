# TTT-Discover digest
Yuksekgonul et al. 2026, "Learning to Discover at Test Time". Refs are to /tmp/papers_txt/ttt_discover.txt (LNNN). Read all 4,419 lines; skipped only the reference list L999-1228 (grepped it for URLs and for the refs cited here). Verbatim Triton/MAGIC/circle-packing code (L1372-1652, L1732-2236, L2299-3072) and the kernel/AHC prompts (L3320-4330) were read but are summarised in one line each.

## 1. Method
- Setup: one problem, one continuous reward R(s) (L126-139). Actions are thinking plus code. A state is a candidate solution (L140-148). Algorithm 1 (L207-220) loops: sample (s_i, c_i) from reuse(H_i), sample an action, transition, score, add to the buffer, take a train step. It returns the argmax-reward state, not the policy (L220, L226-231).
- Why not naive RL: it maximises the mean and ignores the SOTA. Restarting from empty gives a short horizon. Expected reward collapses onto safe actions (L233-245).
- **Entropic objective**: J_β(θ) = E_{s~reuse}[ log E_{a~π}[ e^{β(s)R(s,a)} ] ]. Its gradient weights ∇log π by w = e^{βR}/E[e^{βR}] (L249-257). As β→∞ it tends to the max (L263).
  - Advantage: A = w − 1 − λ·log(π_θ/π_θ0). The −1 is the baseline because E[w]=1. The KL term is a penalty against the *initial* weights θ0 (L259-260).
  - A constant β=2 (from [29]) was hard to tune: too large early is unstable, too small late makes advantages vanish (L263-267, L1277-1279).
- **Adaptive β, the exact batch estimator** (L1280-1317):
  - Over the N rollouts that share one start state s, set q_β(n) = e^{βr_n}/Σ_m e^{βr_m}.
  - Solve KL(q_β‖uniform) = Σ q_β(n) log(N q_β(n)) = γ for β ≥ 0 by bisection, with γ = ln 2 fixed (L1291, L1298-1304).
  - Leave-one-out advantage: Ẑ_{−n} = (1/(N−1)) Σ_{m≠n} exp(β̂(r_m − r_max)), and A_n = exp(β̂(r_n − r_max))/(Ẑ_{−n}+ε) − 1 (L1304-1308).
  - Invariant to affine reward rescaling w·r+b with w>0 (L1315-1317).
  - States near the goal with small gains get a larger β; states with outlier jumps get a smaller β (L1310-1315). It is analogous to REPS (L1288-1289).
- **PUCT reuse** (L268-277, L1321-1365):
  - score(s) = Q(s) + c·scale·P(s)·√(1+T)/(1+n(s)), with scale = R_max − R_min over the archive and c = 1.0 (L1325-1330, L1252).
  - P(s) is a linear rank prior, (|H| − rank(s))/Σ(|H| − rank), where rank 0 is the best state (L1331-1337).
  - Q(s) = m(s), the best one-step child reward, once s has been expanded, else R(s). The paper uses the max, not the mean (L1338-1345, L273-274).
  - Update after expanding parent p with best child y: m(p) ← max(m(p), y) for p only; n += 1 for p and **all ancestors**; T += 1 (L1347-1351).
  - Archive: insert the top-2 children per expanded parent, cap the archive at the top-1000 by R, always keep the seed states (L1353-1355).
  - The **full lineage (ancestors and descendants) is blocked** from the same batch, for diversity, in place of AlphaZero's virtual loss (L1364-1365).
- Reuse includes previous code and its output, not only the state:
  - The prompt carries "the last code we ran", the bound before and after, the truncated stdout of that program, and the parent construction as global `height_sequence_1` (L3121-3148).
  - So reuse is in effect the paper's "state-action reuse" with context c_i (L178, L212).
- **Groups**: 512 rollouts per step = 8 groups × 64. Each group shares one start state and context chosen by PUCT (L286-288, L1245).
- **Optimisation**: 50 steps. One gradient step on the whole batch, with no off-policy steps. Importance-sampling correction for the sampler/learner mismatch [82] (L285-290).
  - Adam, lr 4e-5, β1 0.9, β2 0.95, ε 1e-8. LoRA rank 32 (L1246-1248).
  - λ (KL) = 0.1 for most tasks and 0.01 for AHC (L1249, L1259-1260). AHC058 used lr 2e-5 (L2276-2278).
  - Settings fixed after the early iterations of the project (L860-862).
- **Model and context**: gpt-oss-120b, reasoning effort high, temperature 1.0 (L285, L291, L1236-1240).
  - 32,768-token window on Tinker. Prompt plus thinking is capped at 26,000 tokens (22,000/25,000 for AHC, L2274-2277).
  - At the cap, the paper teacher-forces "... okay, I am out of thinking tokens. I need to send my final message now." (L291-296, L1241-1243).
- **Cost**: about $500 per run of 50×512 on Tinker, assuming 3k prompt and 16k sampled tokens on average (L296-298). The abstract says "a few hundred dollars per problem" (L26-27).
  - Our arithmetic from those numbers: 25,600 rollouts × ~19k tokens ≈ 0.49B tokens per run.

## 2. The environment for maths problems
- State: a step function as a numeric array. Action: thinking plus Python that builds a new function or modifies one. Transition: s' = Python(Parse(a)) (L329-334, L105-113).
- Reward:
  - For minimisation: ∝ 1/bound. Otherwise: ∝ bound (L338-339, Table 1 L106-110).
  - 0 on timeout or on a failed validity check (support, sign, integral) (L333-338, L116).
- AC1 verifier (L1660-1663):
  - Bound = 2n·max(f∗f)/(Σf)², with discrete autocorrelation.
  - Input must be a non-empty list of non-negative floats, clamped to [0, 1000], with sum ≥ 0.01. Invalid input returns ∞.
- AC2 verifier: ‖f∗f‖₂²/(‖f∗f‖₁‖f∗f‖∞), with a piecewise-linear (Simpson-like) L2 rule on [−1/2, 1/2] (L1663-1665).
- Erdős: h in [0,1] with Σh = n/2. The bound is max(np.correlate(h, 1−h, "full")·dx) (L3283-3292). The verifier drops sequences with more than 1000 values (L1670).
- Initial states:
  - AC: a random value in [0,1] repeated 1000-8000 times, "or loading a state-of-the-art construction when available" (L1658-1659). For the AC1 record, L435-436 says it started from scratch.
  - Erdős: 40-100 samples near 0.5 with perturbations (L1669).
  - In general the buffer is initialised with random valid states (L335-336).
- Time and resources: the text says 10 minutes per action (L337). The appendix says 1 GB, 2 CPUs and "up to 1100 seconds" (L1666, L1671). The prompt tells the model it has 1000 s, and that no return by then gives −∞ (L3111-3113). These three disagree.
- Code rules (AC1 prompt, L3161-3175): define `propose_candidate`; scipy, numpy, math, and cvxpy with CBC/CVXOPT/GLOP/GLPK/GUROBI/MOSEK/PDLP/SCIP/XPRESS/ECOS; up to 2 CPUs; top-level helpers only (no closures or lambdas); no filesystem or network I/O; `evaluate_sequence` is pre-injected and may be called freely (L3117-3119); print progress (shown back); include a docstring.
- Prompt content (L3084-3175):
  - The verifier source is included verbatim.
  - The Matolcsi-Vinuesa LP iteration is given as the "previous state of the art approach", described in full: f ← (1−t)f + t·g, where g solves max Σb subject to ‖f∗g‖∞ ≤ M (L3096-3107).
  - A target is stated: "lower it to at least 1.5030" (L3129-3130). The prompt also notes that larger sequences in the 1000s "often have better attack surface" (L3114-3115).
  - It ends: "do something different … Unless you make a meaningful improvement, you will not be rewarded" (L3152-3155).
- Cheating prevention: the paper does **not** discuss reward hacking. Safeguards described: validity checks and clamp (L1662-1663); no-I/O rule (L3167); verifier pre-imported, not model-written (L3169-3170); kernels checked against a PyTorch reference (L1688-1690); AHC scores only if all 150 tests pass (L2261-2262); denoising Poisson band [0.97, 1] (L2287-2288).

## 3. Results table
| Problem | best human | prior AI | Best-of-25600 (120b) | OpenEvolve (120b) | TTT-Discover 120b | TTT-Discover Qwen3-8B |
|---|---|---|---|---|---|---|
| Erdős ↓ (L358-366) | 0.380927 | 0.380924 (AE, AE-V2) | 0.380906 | 0.380965 | **0.380876** (600 pieces, asymmetric, L392-395) | 0.380932 |
| AC1 ↓ | 1.50973 | AE 1.50530, AE-V2 1.50317, ThetaEvolve 1.50681 (1.50314 with SOTA reuse) | 1.51004 | 1.50719 | **1.50287 in Table 2 (L366); 1.50286 in the text (L433, L469, L482)**, 30,000 pieces | 1.50525 |
| AC2 ↑ | 0.9015 | AE-V2 0.9610 (50k pieces, L432) | 0.9344 | 0.9449 | 0.9591, no record (L437-439) | 0.9472 |
| Circle n=26 / 32 ↑ (L486-491) | – | AE-V2 2.635983 / 2.939572 | – | – | – | 2.635983 / 2.939572 (matches, no gain) |
| TriMul µs ↓ A100/H100/B200/MI300X (L579-586) | 4531.5 / 1371.1 / 1038.9 / 2515.8 | n/a | 9219.7 / 5390.3 / 3254.9 / 4902.0 | – | 2198.2 / 1161.2 / 914.2 / 1555.7 | – |
| MLA-Decode MI300X µs, 3 instances (L598-606) | 1653.8 / 1688.6 / 1668.7 | – | 2286.0 / 2324.1 / 2275.2 | – | 1669.1 / 1706.1 / 1671.3 (not significant, L613-615) | – |
| AHC039 / AHC058 ↑ (L693-702) | 566,997 / 847,674,723 | ShinkaEvolve 558,026; ALE-Agent 550,647 / 848,373,282 | 554,171 / 772,429,752 | – | 567,062 / 848,414,228 (1st place) | – |
| Denoise score PBMC / Tabula ↑ (L758-767) | MAGIC 0.64 / 0.64 | – | 0.62 / 0.65 | 0.70 / 0.71 | 0.71 / 0.73 | – |
- The ThetaEvolve, AE and TTT AC1 constructions have 1319, 1319 and 30,000 pieces (L468-471).
- Qwen3-8B details (L450-456):
  - It is the base `Qwen/Qwen3-8B`, because the DeepSeek-R1-0528-Qwen3-8B that ThetaEvolve used is not on Tinker.
  - Run at 50×512, versus ThetaEvolve's 65×512 (32×16).
  - It beats ThetaEvolve on both AC problems, and per L370-371 it beats AlphaEvolve too. On AC1, 1.50525 vs 1.50530 is a margin of 5e-5.

## 4. Ablations
All ablations are on **TriMul H100 only**, one run each, timed by the paper's own evaluator rather than the leaderboard (L801-827). Best runtime in µs, lower is better; best human is 1371.1 (L810-820):
| train | reuse | µs |
|---|---|---|
| adaptive entropic (full method) | PUCT | **1203.10** |
| constant β=2 entropic | PUCT | 1483.83 |
| expected reward | PUCT | 1985.67 |
| no TTT | PUCT | 2060.70 |
| adaptive entropic | ε-greedy (ε=0.1) | 1328.89 |
| adaptive entropic | no reuse | 5274.03 |
| naive RL (expected reward) | no reuse | 5328.73 |
| Best-of-N | none | 5352.36 |
- Readings (L850-855): constant β gains fade late; expected reward is slower overall; no TTT stagnates in mean and max; ε-greedy works reasonably well (an early lucky kernel), though lack of exploration hurt more in other domains; no reuse and naive RL gain little.
- Reuse is the largest single factor: dropping it costs 1203 → 5274.
- The full method's 1203.10 here differs from the leaderboard figure of 1161.2 (Table 4), because the measurements come from different evaluators (L826-827).
- Fig. 4's caption gives "N = 50 × 512 = 256000"; that is an arithmetic slip for 25,600 (L847 vs L314-315).
- The paper says it ran no tuning of PUCT c, lr, batch size or a β schedule (L856-860).
- The only model-size evidence is Qwen3-8B vs 120b (Table 2). There is no math-domain ablation, no seeds and no variance.

## 5. Details on the autocorrelation runs specifically
- Algorithmic progression the policy found by itself (L440-449):
  1. Gradient-based optimisation (Adam with a softmax parameterisation) reached about 1.510.
  2. LP following Matolcsi-Vinuesa [46] took it from about 1.510 to 1.504.
  3. The final gains came from restricting optimisation to **near-tight constraints**. Each LP constraint bounds one convolution position. The policy kept only the top-K positions where f∗f is largest in the LP. For gradient methods, it used gradients from **all near-maximum positions** rather than only the argmax.
- The authors say they "never intervened" (L449). However, the LP approach was written into every prompt as the prior-SOTA hint (L3096-3107). So step 2 was prompted, not discovered.
- Construction: 30,000 pieces, from scratch, not refined from AlphaEvolve (L433-436, L482).
- Compute: the same 50 steps × 512 rollouts as every other problem (L285-287, L455). No AC-specific wall-clock or $ figure is given; the generic figure is about $500 (L298). The scoring sandbox gets 2 CPUs and 1 GB per rollout (L1666).
- The sample prompt shows a run going 2.0 → 1.5173 at length 1000 (programs printing at length 1500) (L3127-3144). For AC2, the target 0.97 was not reached (0.959 vs 0.961) (L3223, L437-439).
- An expert (Torlo) says verification is a direct evaluation over the discrete grid plus a norm check (L519-528).

## 6. What transfers to our setting, and what does not
Transfers:
- **The adaptive-β LOO entropic advantage** is a drop-in replacement for GRPO's group-normalised advantage. It needs only per-group rewards, a scalar bisection and γ = ln 2. It is affine-invariant, so a 1/bound or bound reward needs no normalisation (L1292-1317).
  - Keep the KL-to-θ0 penalty inside the advantage, with λ = 0.1 (L259, L1260).
- **PUCT over the archive** can replace or augment the island-plus-weighted-parent selection. The key parts are:
  - Q = max child reward;
  - the rank prior;
  - visit counts backpropagated to ancestors;
  - lineage blocking within a batch;
  - top-2 children per parent and an archive cap of 1000 (L1325-1365).
  - It needs no RL, so the frozen-model AlphaEvolve loop can use it today. The "No TTT + PUCT" row (2060.70) still beat Best-of-N by far (5352.36) (L815, L820).
- **Group structure**: many rollouts from one start state, with groups as start states, maps directly onto GRPO groups. The paper uses 64 per group, 8 groups per step (L286-288). On T4/L4 hardware, cut the group count before cutting the group size, because the entropic estimator needs a within-group spread.
- **Prompt design** we can copy into our sandbox prompts (L3084-3175): verifier source; parent code plus truncated stdout plus before/after scores; parent construction injected as a global; an explicit numeric target; "do something different"; cvxpy and LP solvers allowed.
- Qwen3-8B with this recipe beat ThetaEvolve and AlphaEvolve on AC1 (1.50525) (L365, L455-456). So 8B-class open models are viable for the loop, though not for the record.
- LoRA rank 32, lr 4e-5, Adam β2 0.95 and one on-policy step per batch are standard settings that fit our GRPO+LoRA build (L1246-1248, L289-290).

Does not transfer, or needs scaling down:
- Tinker API: hosted LoRA training plus sampling. The importance-sampling correction exists only because of the Tinker sampler/learner mismatch. With vLLM sampling and a separate HF/PEFT learner we have the same mismatch, so we should keep the correction (L288-289).
- gpt-oss-120b at reasoning effort "high" with a 26k thinking budget. That is about 0.49B tokens per run (our arithmetic from L297), far beyond a free T4 budget. An 8B model at 4-8k tokens is our realistic regime, and the paper gives no data for short context.
- 512 rollouts per step with 2 CPUs per scorer, up to 1100 s each. That needs hundreds of CPU-hours per step-batch if scorers run the full budget. We need short sandbox timeouts or asynchronous scoring.
- The record needed the 120b model. Qwen3-8B stopped at 1.50525 (L365, L366).

## 7. Gaps they leave open (candidate contributions)
- No ablation on maths. We do not know whether the RL updates or the PUCT reuse produced the AC1 record. A PUCT-only run (no TTT) on AC1 with an open model is cheap and unanswered.
- One seed per configuration and no variance anywhere (L822-828). Repeatability of a 1.50286-level result is unknown.
- The prompt hint (the LP method) is not ablated. How much of the gain from 1.510 to 1.504 depends on the hint is unknown (L3096-3107 vs L449).
- Their 30,000-piece construction was not polished further. ThetaEvolve's SOTA reuse gained 3e-5 over AE-V2 by refining (L362, L422). Refining TTT's construction with our L-BFGS or near-tight-set LP could beat 1.50286. Our notes say we are at 1.502882 from AE-V2 at n=5276.
- AC2 was not won: 0.9591 vs 0.9610 (L437-439).
- No small-model or short-context study beyond one Qwen3-8B run, and no LoRA-rank, lr or PUCT-c sweeps (L856-862).
- Continuous rewards only. Sparse, binary and non-verifiable rewards are flagged as future work (L977-980).
- Floating-point verification only; no exact or rational certification of the bound is described (L1660-1663). Interval or exact-rational certification of the 30,000-piece function is open.
- The evaluation details are internally inconsistent: timeouts of 600, 1000 and 1100 s (L337, L3111, L1666); AC1 given as 1.50287 vs 1.50286 (L366 vs L433); the Fig. 4 N.

## 8. Code and data release
- Claims with no URL printed in the text:
  - "can be reproduced with our publicly available code" (L24-25);
  - "Our state-of-the-art constructions are released and can be validated in our codebase" (L372);
  - the same wording for kernels (L595), AHC algorithms (L705-706) and denoising (L770-771).
- Footnote 1 reads only "See leaderboards" (L564). The hyperlink was lost in the PDF-to-text conversion.
- The paper says its AHC submissions are "publicly available" on AtCoder, also without a URL (L706-707).
- The only URLs in the file are references:
  - https://atcoder.jp (L1006)
  - https://atcoder.jp/contests/ahc039/submissions/59660035 (Sakana's submission, ref [56], L1136)
  - https://sakana.ai/ahc058/ (L1138-1139, split across two lines)
  - "https://fengyao. notion. site/off-policy-rl" (L1208-1209, spaces as extracted)
- The repo URL must come from the arXiv page or PDF hyperlinks, not from this text.
