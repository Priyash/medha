# Medha research log — continual learning in weights (started 2026-11-29)

Goal: find a LEAD (specific, testable mechanism) for continual knowledge writes over 100s of sequential updates
without forgetting or plasticity loss, that survives prior-art checks. Baseline = "dream distillation"
(frozen-original teacher w/ memory in context -> student w/o context, forward KL half TF / half on-policy,
grads only into TF-IDF-selected memory slots (SMF), KL drift anchor, weakest-first replay, test-suite gate + rollback).

Repo note: medha/cortex/memory_layer.py is a FLAT cosine key memory (N slots, top-k), not product-key; TF-IDF
slot selection via bg_counts. ~1.2M-param cortex.

---
## Round 0 — verify baseline claims

- O'Neill et al., "Can a Language Model Learn Facts Continually in Its Weights?" arXiv 2607.11020 (https://arxiv.org/abs/2607.11020).
  - v1 (https://arxiv.org/html/2607.11020v1) contains the numbers we cite: study retention 25–28% plateau at 100 writes (Sec 4.3,
    Fig 7; another extension gives 33.0–37.7% at k=100); frozen teacher 54% retention / KL 0.48 / +2 capability vs own-merges
    21% (34% excl. capped outputs) / KL 1.70 / −31 points (Sec 6.2); capability loss follows KL from original, Spearman rho=0.83
    over 12 conds (0.946 over 16) (Sec 6.1); "Interference is caused by the incoming write" (Sec 7.2, +37.6 pts CI [28.9,46.3]).
  - v3 (https://arxiv.org/html/2607.11020v3, 2026-10-05) is REVISED: stops at 20 writes in text; frozen-teacher numbers only in Fig 7;
    rho=0.83 not in text. Cite v1 explicitly for those numbers.
  - KEY v3 mechanistic clues: (a) failed facts keep median 69% of write-time log-prob gain on canonical statement ("lost access,
    not erasure"); (b) 68.8% of 327 wrong answers on failed facts contained content from a LATER-written fact (intrusion);
    (c) with all 20 facts in prompt, 77.4% strict acc; (d) O-LoRA orthogonal subspaces did NOT help (44.4 vs 46.7%);
    (e) update size not controlled (repeated statement may cause bigger weight change).
- Cortex (Zhang et al.) arXiv 2610.20399: prospective queries + distill context-conditioned outputs into LoRA or structural FFN
  updates; 50 sequential edits on 14B: 88.9% gain recovered, 99.8% non-target retained. No failure modes reported on abs page.

=> Biggest unexplained failure for Round 1: retention decay is dominated by ACCESS INTERFERENCE (later facts intrude on retrieval
   of earlier ones; traces persist). Hypothesis: in a memory-layer model this is slot/address collision between the incoming
   write's read set and earlier memories' read sets.

## Round 1 — failure: same-kind displacement ("lost access, not erasure")

Evidence gathered:
- Base Labs blog (Kirkby, Liu, Psenka, Oct 2026) https://labs.baseten.co/articles/why-do-models-forget-facts-that-they-iteratively-learn
  (extends 2607.11020; talkie-13B, 20 real sports facts, rank-16 LoRA merged per write): recall 91% at write -> 33% after 20;
  loss abrupt and caused by later facts OF THE SAME KIND; true-answer logprob drop 4.9 nats (unrelated later write) vs 17.9
  (related topic) vs 25.6 (same topic); relearn 80% lost facts in 13 steps; deleting newer write restores old (p 1e-7 -> 0.998);
  61% of wrong answers to held-out pre-1931 questions were newly-written answers; activation patching localises effect to late
  MLPs (layers 30-40), restoring late-MLP activations recovers ~90%, removing newer update from those MLPs ~55%.
  Their mechanism: "later fact of the same kind attaches a stronger answer to a SHARED READOUT" (key-value view). No fix proposed.
- SMF 2510.15103 (html): IDF uses 1000 STATIC DCLM background batches; ranking per batch; 1M slots, k=32, 4 heads; t=500 facts;
  does NOT quantify cross-fact slot overlap; lists sequence-level ranking and input-dependent t as future work.
- SMF follow-ups: 2604.05248 (Goyal et al.: KL-divergence slot selection vs background, Qwen2.5-0.5B retrofit);
  2605.03229 (Gupta et al.: SMF vs LoRA/FT on MedMCQA; KL vs TF-IDF rules trade off forgetting metrics). Neither does
  memory-aware or sibling-aware IDF (abstract-level check).
- "Atoms, Not Knowledge" 2610.25317 (hash-addressed memory writes): coverage 98% at 50 facts -> 12.7% at 1000 at fixed
  budget; table size not binding; interference under load fits exponential (R^2=0.98), mechanism unresolved.
- "Language Models Need Sleep" 2606.03979 (Behrouz et al.): upward distillation small->large + RL "dreaming" curriculum.
- Editing w/ codebooks (prior art for key allocation): WISE 2405.14768, MEMOIR 2506.07899, HoReN 2605.08143 (Hopfield
  codebook, 50K edits), SoLA 2603.11239 (per-edit LoRA + semantic router), NMKE 2510.22139 (knowledge-specific vs
  knowledge-general neurons via entropy masks).

Hypothesis H1: in a memory-layer model, SMF's generic-background IDF cannot see slots shared by facts of the SAME relation
(DCLM rarely contains those templates), so every same-kind write picks the same "relation slots" -> shared readout ->
displacement. Intrusion on sibling prompt s from writing slot j: ~ w_j(q_s) * <dv_j, readout of new answer>. Only slot choice
(w_j(q_m) >> w_j(q_s)) or explicit sibling constraints can prevent it.

Candidates:
- A "Sibling-IDF": choose slots by selectivity vs SAME-KIND sibling prompts (+ stored read-sets of old memories), not vs generic background.
- B "Sibling-contrast distillation": distil frozen teacher (with m in context) on sibling prompts (same relation, other subjects) so
  write becomes subject-gated; for old same-kind memories use teacher with THEIR context (targeted replay).
- C "Pattern-separated key allocation": fresh slot, key = q_m with sibling-query subspace projected out (dentate-gyrus style).
- D "Readout null-space on slot values": rejected on analysis — dv_j enters every reader of slot j additively, so no value-space
  projection can protect a co-reader; reduces to slot choice (A).

### Round 1 kill-searches (A/B/C)
- "knowledge editing same relation interference ..." -> Related Knowledge Perturbation (same-subject) 2502.06868; RoSE "Covariance
  Trap" 2603.15518 (same-subject generalisation); Relation Also Knows 2408.15091. None selects memory slots vs same-relation siblings.
- "contrastive parameter selection target vs neighbor ..." -> STO 2611.12995 (l1-sparse target hidden states; interference in
  parameter space correlates with target-state interference; no slots); EngramEdit 2610.10533 (Engram n-gram memory; penalises
  updates to frequently reused embeddings = IDF-like weighting, not sibling-aware); NAMET/neighbor-assisted 2503.11895.
- "pattern separation dentate gyrus key allocation memory layer LM" -> HiCL 2508.16651 (vision, DG-style sparse coding + MoE
  gating), Semi-parametric consolidation 2504.14727. Not memory-layer slot writes.
- SMF IDF check: 2604.05248 PDF: KL slot score vs background df from <=200 batches computed BEFORE finetuning, never updated
  with learned facts; no overlap/collapse analysis; single adaptation stage (no sequence). -> gap confirmed for memory-aware selection.
- Overlap-driven forgetting is now established in general: Kaplan et al. 2604.15574 ("forgetting grows with the overlap
  between new and stored facts", associative-memory model; fix = self-distillation SFT / freezing). Not a slot-selection rule.
- ALOE 2609.29269: learns semantic ADDRESSES for a gated low-rank operator from paraphrases + same-SUBJECT hard negatives;
  gate calibration. CLOSEST to C (allocation with negatives). Not memory-layer, not same-relation, no distillation.
- Self-Consolidating LMs (SCoL) 2605.07076: meta-RL picks which layers to update; selections sparse, high-Fisher.
- STOC 2605.10640: theory: regularisation only changes convergence speed; replay changes dynamics. Attention-contribution replay.

Refinement: A + C fuse into "exact discrete null-space writes": with hard top-k reads, slot j has EXACTLY zero effect on a
query q whose top-k excludes j (if keys frozen). So AlphaEdit's null-space (2410.02355) becomes exact & free in a memory
layer: write only slots outside top-k of a PRESERVED query bank (background + stored probes of old memories + same-kind
siblings); if too few such slots (slot collapse), allocate dead slots with key placed near m's queries and verified below
the k-th score of every preserved query (margin). B (sibling-contrast distillation) kept as the loss-side complement.

### Round 1b — kill-searches for "exact discrete null-space writes" (EDN)
1. "null-space projection memory layer top-k sparse key-value ... exact non-interference" -> nothing doing it. Found
   Representation Drift: LoRA vs N-gram Memory 2610.14921 (Hao Wu): memory-table-only updates keep generic drift ~25% flat,
   BUT "stored tasks interfere with one another" inside the memory (~as much old-task NLL loss as shared LoRA); forgetting
   tracks drift on each task's OWN inputs from its learned checkpoint (rho=0.85; 0.71 Llama-3-8B). States the open problem.
2. "AlphaEdit null space product key memory layer" -> AlphaEdit 2410.02355; AlphaEdit reproducibility 2606.26783 (protection
   bounded at long sequences); BetaEdit 2605.09285 (null space only APPROXIMATE in dense layers -> leakage). None in memory layers.
3. "MoE continual learning freeze experts routed by previous tasks" -> LLaVA-DyMoE 2603.27481 (routing drift: old tokens routed
   to NEW experts; fixes by token-assignment guidance + routing regularisers; no exactness). = analogue of the key-allocation
   hazard; our margin check is the exact, bank-based version.
4. "memory layer dead/unused slots reallocate keys" -> FwPKM 2601.00671 (TTT-style updates of activated PKM slots; abstract
   gives no interference handling); PKM 2010.03881. Nothing on reallocating dead keys for writes.
5. MEMOIR 2506.07899 (html v4) read in detail: residual copy of one FFN proj; TopHash = top-k activation (centered by mean of 100
   irrelevant prompts) + fixed random permutation; masks NOT guaranteed disjoint, similar prompts deliberately share masks;
   inference routes by mask-overlap threshold. -> same-relation edits would SHARE masks; no preserved-query exactness.
   ZsRE LLaMA-3-8B T=1000: avg 0.93 vs AlphaEdit 0.72, WISE 0.77, GRACE 0.79.
Also relevant prior art (from my knowledge, ids believed correct): GRACE 2211.11031 (codebook + deferral radius, split on
conflict), PackNet 1711.05769 & HAT 1801.01423 (freeze params used by old tasks), MIR 1908.04742 (interference-targeted replay),
DER 2004.07211 (replay stored logits from learning time).
Status: EDN SURVIVES so far (increment = exact per-query isolation via top-k membership + same-kind sibling bank + margin-
checked dead-slot key allocation + distillation into allocated values). Needs 2-3 more phrasings.
Killed: "own-input snapshot anchor" (store probe logits at gate time and replay) = DER/DER++ 2004.07211 -> dropped.

## Round 2 — failure: what in the incoming write's DISTILLATION TARGET causes interference?
Evidence:
- O'Neill v3 (2607.11020v3): after 20 writes, on-policy forward-KL distillation retains 27%, reverse-KL 31%, off-policy 13%,
  vs SFT on varied examples 46% -> distillation from a context-conditioned teacher retains WORSE than varied SFT.
- "Privileged, but Biased" 2608.04794 (Microsoft, Aug 2026): PI-conditioned teacher's targets are pulled toward the in-context
  trajectory (PI bias score 0.52 vs <=0.02 for another correct solution); 55.4% of per-token loss on stopwords/punctuation/
  uncertainty markers; off-path KL 0.31 vs on-path 0.08. Reasoning only; NO corrective formula; no knowledge/CL.
- Priming: Sun et al. 2504.09522 ("How new data permeates LLM knowledge and how to dilute it", ICLR 2025): learning a fact primes
  it in unrelated contexts; predicted by pre-training keyword probability; stepping-stone augmentation + ignore-k pruning cut
  priming 50-95%. This is STUDENT-side priming from SFT, not teacher-side.
- RoCo-ACE 2607.24771: contrasts reference-free vs reference-conditioned likelihood ON THE SAME ROLLOUT to REWEIGHT tokens the
  reference supports (amplifies context effect); + anchored correction. Not a sibling-based subtraction.
- APD 2611.00852: OPD under-injects document knowledge (reverse KL weak on unlikely tokens; coverage drops with length); gated
  move toward forward KL. Not about leakage.
- CAD 2305.14739 (context-aware decoding) amplifies l(x|c)-l(x) at decoding; not used as a distillation target.

Hypothesis H2 ("context-presence leakage"): the student never sees the context, so any part of the teacher's context effect
D(x)=l_T(.|m,x)-l_T(.|x) that does NOT depend on the prompt's subject (generic "a memory is present" shift + template-level
priming of m's object) can only be learned as an UNCONDITIONAL shift -> global drift (KL damage) + same-kind intrusion.
Candidate E "Sibling-subtracted teacher" (SST): target logits l*(.|x,y<t) = l_T(.|m,x,y<t) - lam*[l_T(.|m,x',y<t) - l_T(.|x',y<t)]
averaged over sibling prompts x' (same template/relation, different subject), same continuation prefix y<t.
Kill-searches so far: (1) "context distillation teacher priming bias ... debiased teacher" -> 2608.04794 (no fix), (2)
"context-aware decoding as distillation target contrastive teacher" -> RoCo-ACE 2607.24771 (reweighting, not subtraction),
CAD 2305.14739, (3) "in-context priming effect frozen teacher ..." -> only student-side priming 2504.09522.

### Round 2b — more kill-searches for E (SST) and EDN, + repo facts
SST kill-searches 4-7:
- "contrastive context distillation negative contexts subtract counterfactual ..." -> COPD 2607.19046 (contrasts low- vs high-
  effort PROMPTS under a frozen teacher as token advantage; reasoning length) ; "On Repulsive and Attractive Teachers" 2609.21561
  (Baumann, Hübotter, Krause et al.): contrastive self-distillation = attract to teacher w/ correct solution, repel from teacher
  w/ incorrect one -> SHARED behavioural shifts cancel. CLOSEST in principle (cancel context-presence shift by contrast).
  Gap: they contrast two CONTEXTS on the same prompt (reasoning); SST contrasts the SAME memory on target vs SIBLING PROMPTS to
  cancel template-level priming, for knowledge writes and sequential retention.
- "self-distillation knowledge injection cancel context-induced shift ..." -> MixSD 2605.16865 (mix tokens of expert (fact in
  context) and naive conditionals; no sequential), iSDFT 2609.24646 (budgeted teacher information, closed-form exponential tilt,
  base anchor), CPSD 2611.31932 (unlearning: with-vs-without-context difference = knowledge direction, reversed).
- "pointwise mutual information teacher target ... subject swap" -> nothing on point.
=> SST is a NEAR-MISS: principle ("difference of two teacher conditionals cancels shared shift") is now well populated in 2026
   (2609.21561, 2611.31932, 2607.24771, 2607.19046). Remaining increment = sibling-PROMPT subtraction specifically against
   same-kind intrusion in sequential knowledge writes. Keep as Lead 3 / ablation, honest about closeness.

EDN kill-searches 6-8:
- GRACE 2211.11031 (codebook, deferral radius; known paraphrase-generalisation weakness).
- Larimar 2403.11901 (Kanerva-style episodic memory, one-shot writes; external memory matrix, not native slots).
- "top-k sparse retrieval memory editing guarantee unchanged outputs ..." -> nothing; only agent-memory 2611.03289 (top-k logs
  leave memory value undetermined). 2605.03229v2 html: keys frozen, values only, AdamW + boolean grad mask hook; 16,384 slots,
  T=512 (3.1%) per step; "we do not isolate update locality"; NO guarantee claimed.
=> EDN still SURVIVES (8 searches).

Repo facts (medha/config.py, consolidation/writer.py, targets.py): tiny cortex d=128, 3 layers, 2048 slots, mem_topk=8,
topt=32 per write, fresh Adam per write on memory.values with row mask (keys frozen; fresh Adam => masked rows get exactly 0
update), anchor = KL to pre-write model on background. PIGEONHOLE: 100 writes x 32 slots = 3200 slot-writes into 2048 slots
(fewer live slots after collapse) => cross-write collisions are GUARANTEED under the current config, independent of method.

## Round 3 — plasticity/capacity, composition, addressing position; more kill-searches
- Plasticity: Zyphra 2606.24752 (plasticity loss in GPT models 5M-314M; onset T=1.3e-5*P^0.8269 task instances; >95% dormant
  units in one layer of 53M model; no smoking gun; remedies untested). Ren, Deng, Hong, Lyle, Gal 2609.33620: forgetting =
  "concentrated collision" (one update sharply disrupts a specific prediction) vs "accumulated erosion"; plasticity loss =
  updates reshape SHARED READOUT geometry. => EDN only adds value rows behind frozen readout: no backbone plasticity loss;
  capacity = appendable rows (~2 KB per memory at d=128, 4 slots).
- Composition is crowded: Two-hop curse 2411.16353; "Write Facts the Way Models Read Them" (Legible) 2611.01519 — representation
  loss at the bridge-reading layer + constraint keeping OTHER SUBJECTS OF THE SAME RELATION unchanged (=> candidate B's
  same-relation locality constraint is PRIOR ART as a loss); NeurIPS 2026 "Anchoring the Bridge Across Hops". Dropped as a lead;
  kept as an EDN RISK (isolated atoms may compose worse; cf. Atoms 2610.25317).
- Reconsolidation: only agent-external-memory versions (2609.16053). Folded into EDN as "bank release on supersession".
- Addressing position (SPA = write at subject positions): Ordo-M (alphaXiv 2608.ordo-m..., no arXiv id; entity-name-addressed
  slots on frozen model, 89.0% own-address vs 2.2% foreign, "zero drift" on stored records); EngramEdit 2610.10533 (n-gram
  addressed). => SPA partially covered; kept as an EDN ablation ("address at answer-start vs subject-last").
  Medha-specific: byte-level tokenizer; prepare() selects slots from queries at ANSWER-BYTE positions (mask = continuation),
  so selected slots are partly "spelling" slots shared by any facts whose answers share byte prefixes.
- EDN kill-searches 9-11: "expandable memory layer append new slots keys from queries" -> Trained Persistent Memory 2603.22329,
  Mixture-of-Memories 2610.25425 (external explicit memory outside router), Expandable dual memories 2511.09871 (vision);
  ELDER 2408.11869 (mixture-of-LoRA continuous association), RECIPE 2405.03279. None: exact top-k isolation in a native memory layer.
- Candidate A (sibling-selective slot scoring, "SSS") kill-searches: saliency(target)-minus-saliency(same-relation counterfactual)
  -> Causal Path Alignment 2506.04042 (Subject-Dominant Memory Interference; route updates via relation-aware states), Relation-
  specific neurons 2502.17355 (exist; deactivating one relation's neurons can IMPROVE other relations -> shared relation
  substrate), RaKE 2311.09053, NMKE 2510.22139, FiNE 2503.01090. None scores memory slots by selectivity vs same-relation siblings.
  COUNTER-EVIDENCE: SMF 2510.15103 Sec 6: ranking against TriviaQA itself (same domain) -> "slightly less retention and
  significantly more forgetting" (pretraining knowledge not protected). => SSS must MULTIPLY generic IDF by sibling selectivity,
  never replace the generic background.

### Round 3b — closest prior art for EDN's allocation step found
- Cortex 2610.20399 (html) Cortex-Structural: adds k NEW SwiGLU channels per edit in parallel to each FFN (k=1 headline,
  0.74M params/edit on Qwen2.5-14B), freezes backbone + all earlier channels; NO selection, gating or exclusion — new channels
  respond to every input; retention relies on KL + hidden MSE + REPLAY of historical queries. Ablation WITHOUT replay:
  40.5% accuracy after 25 subsequent edits vs >96% with replay. 50 edits: CR 88.9%, RR 99.8%. No 100-edit results.
  => This is the closest prior art for "append capacity per write". EDN's increment = new capacity is reachable ONLY through
  hard top-k (exact exclusion of a stored preserved-query bank, margin-verified), so protection does not depend on replay.
  Sharp comparative prediction: EDN with NO replay ~ Cortex-Structural WITH replay; Cortex-Structural-style dense append
  without replay ~40% (as reported).
- Other "zero-forgetting by construction" claims (task-level, not facts in native memory): NIWF 2602.18628 (weight field,
  committed regions, Mistral-7B), MoRAM 2506.21035 (rank-1 associative-memory experts with intrinsic keys), zero-leakage
  reconstruction routing 2604.14375, Brainstacks 2604.01152. Hippocampal-indexing searches -> HippoRAG 2405.14831 (RAG), KV memory
  in the brain 2501.02950 (review). None kills EDN.
- Diagnostic run started: short pretrain (1500 steps) of tiny cortex to /tmp/medha_diag/base.pt to measure slot overlap of
  same-template facts (all FactWorld facts share 3 templates = one "relation").
