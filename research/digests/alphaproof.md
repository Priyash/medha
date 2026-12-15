# Digest: AlphaProof Nexus, "Advancing Mathematics Research with AI-Driven Formal Proof Search" (2026)
Refs are alphaProof_ML.txt:LINE. Skipped: references 629-928, proof write-ups 1900-3684, verbatim prompts 1290-1500 (skimmed), plot debris in Figs 9-11.

## 1. What was done
- Gemini 3.1 Pro edits a Lean sketch (theorem with `sorry`) by search-replace; Lean errors feed the next turn (:106-113).
- Agents: A basic, B +AlphaProof tool, C +evolution (population/Elo), D both (:114-136).
- D ran on 353 Erdős statements, stopping at 3000 episodes (:236-239): 9 solved. Also 44/492 OEIS (:341).
- Post-hoc ablation on those 9: basic A also solved all 9, costlier on hard ones (:77-80).
- SafeVerify checks every accepted proof against axiom injection and statement change (:1021-1025).

## 2. Numbers that matter
- Episode: max 5 AlphaProof queries, 90 edits (:1148-1149). Unfinished episode leaves a lessons-learned comment for the next (:213-215); invalid output reverts (:1025).
- D controller: root sketch plus M=2 inspiration sketches (:1133); prompt carries plan and AlphaProof feedback, with random nudges ("decompose", "combine", "new approach") (:1140-1143). Sketches enter the population only if they compile and keep the theorem (:1150-1152).
- Goal cache: deep hash of Lean state, reuse proofs across sketches (:1240-1250). AlphaProof budget 400 simulations (:1254).
- Matchmaking: Gemini 3.0 Flash ranks P=7 sketches per call (:1182-1183) on strategy clarity, plausibility of remaining goals, novelty (:1184-1185). Plackett-Luce, Gibbs I=1000, burn-in 200 (:1186-1193); Elo = 1200+400*log10(lambda) (:1199). Match sets by Thompson sampling (:1203-1209); ties random (:1212).
- Parent choice: top-64 by Elo, normalised, P-UCB with c=0.2, "chosen empirically" (:1218-1230).
- 10 subagents x 10 attempts for C/D; A/B 100 single-subagent attempts, K-curves simulated by chunking (:558-566).
- Cost: "few hundred dollars" per solved problem (:32); AlphaProof about 27.5 TPU-h, $60, excluded from plots (:588, :541-546).
- Ablation: B >= A, clearly better on 12(ii), 125 (:570-571). D beats A/B on #138, #125 at 2x-5x savings, but about half as cost-efficient elsewhere (:571-573). D with one generator sampling the database underperformed basic (:1678-1682). 3 or 6 agents did not beat 10 on the hardest (:1682-1684).
- Controls: Flash / Flash-Lite provers, 0 solved at K=100, 24 h (:1831-1834); AlphaProof alone, about 64 v6e-h, 0/9 (:1835-1837); Codex GPT-5.5 7/9 (:580-581); Claude Code Opus 4.7 0/9 (:581, :1881-1888).

## 3. Failed or failure modes
- Binary verifier gives no gradient; LLM relative rating substitutes (:222-227).
- Core difficulty hidden in one `sorry` in a restated helper lemma; prompting against it failed (:327-330).
- Top-Elo sketches leaned on `sorry` lemmas falsely claimed as literature results (:331-333).
- Misformalization exploited (density wording) (:324-325).
- AlphaProof TTRL deliberately unused to spend compute on LLM calls (:1165-1168).
- High cost variance (:584-585); finding tractable problems cost extra (:586-587).

## 4. What they do that we do not
- Persistent population of partial attempts conditioning new episodes.
- 7-way LLM ranking with Bayesian Plackett-Luce to score non-passing candidates.
- Subgoal decomposition, cheap specialist solver, global goal cache.
- Anti-hack integrity check; test lemmas against misformalization (:340).
- Notes carried between episodes.

## 5. Stated limits and weak support
- Stated: gains where Mathlib is mature and tasks decompose (:612-614); LLM bias, high search variance (:615-616); D's edge may diminish (:611).
- Weak: ablation only on the 9 problems D solved (selection); C/D single point estimates, no variance (:539-540, :566-567). No Elo-vs-uniform ablation, no rater-accuracy test; c and top-64 tuned ad hoc. Prover is a frontier LLM, nothing trained; no 4B evidence.

## 6. Testable implications
1. Plain verifier-feedback loops may beat pooled selection. Check: matched-budget independent loops with failing-test feedback vs pooled sampling, 50 tasks.
2. Database sampling without async parallel workers hurt (:1678-1682). Check: archive-conditioned generation with 1 vs 4 workers, equal tokens.
3. Judge-ranked partial credit is gameable (:327-333). Check: Spearman of Qwen3-4B judge rank vs hidden-test pass fraction on 200 failed samples before using judge Elo as fitness.
