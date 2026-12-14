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

## Round 4 — EDN separability failure (coordinator results) and repair experiments (on results/base_world.pt)
Coordinator (main thread) reported: IsolatedSlotTarget admits ZERO raw-query keys (bank 7600 queries, kth cos mean 0.26,
min 0.06, max 0.59; answer-position queries of a new fact have nearest-bank cos 0.80-0.999; each key violates 2.4k-4.9k bank
queries). Per-key optimisation (repair d) gets 12/15 answer positions near-feasible on a background-only bank, but with the
full 15.6k bank strict allocation gives 0/3/0 slots and recall 0; EOS positions infeasible.
Head-to-head (40 writes, seed 0): sft-lora+replay ret .87/bg .75; dream-lora+replay .80/.80; dream-sparse+replay .63/.59;
sft-sparse .55/.55 -> TF-IDF sparse writes at 2048 slots damage background MORE than LoRA (pigeonhole).

My diagnostics (scripts in research/):
1. diag_separability.py (12 new facts, bank = 200 bg facts x 3 templates, all positions, 7600 q): optimised-key max-min
   margin by position type: bos -0.053 (0/12 admissible), template -0.056 (0/12), key bytes -0.050 (0/12),
   KEY-LAST +0.032 (10/12), ANSWER-START +0.045 (11/12), later answer bytes -0.062 (0/12). Raw-query margins all -0.6..-0.96.
2. diag_subject_gated_write.py: keys only at key-last + answer-start. With the full bank (12.9k incl. reading tasks) only
   0-3 of 6 keys admitted; bank logits bit-identical (max|dlogit| = 0) but at-write recall 0. PATHWAY UPPER BOUND (no bank
   check): writing only at these 2 positions still gives recall 0 (CE 5.5 -> 2.4): the frozen downstream layer does not
   carry a single-position write to later answer bytes. Keys at ALL answer positions without a bank check: recall ~0.9 but
   background 1.00 -> 0.45 after 3 writes (raw keys leak massively). => in this model a fact MUST be written at answer-byte
   positions, where raw queries are template/position dominated.
3. /tmp nn test: after MEAN-CENTRING, fact identity is present at answer positions: template0->template1 nearest-neighbour
   same-fact rate 0.95 (answer start), 0.82-0.93 (answer bytes, query), 0.93-0.98 (hidden), 0.40 at EOS (chance 0.005).
   => subject information is there, it is just a small component riding on a huge shared template/position component.
4. REPAIR = second, whitened address for appended slots (diag_whitened_side_write.py): native top-k untouched; appended
   slots read via a(x)=normalise(W(q-mu)), W = ZCA of bank queries; hard gate cos(a,kappa)>theta with theta = bank max + 0.02;
   one key per answer offset (centroid over templates), fallback per-template keys. 20 writes: RETENTION 0.950 = at-write
   0.950; bg_in 1.000 (in bank, exact); bg_out 0.953 (held-out bg facts NOT in bank: -4.7 pts); reading 1.000; bank
   max|dlogit| = 0.0; 132 side slots (6.6/fact). Uncoverable offset is almost always 4 (EOS-predicting) — harmless when the
   native model already ends 4-byte answers.
   Without fallback (centroid only): retention 0.15 (a missing offset kills recall).
Running: 100-write version -> /tmp/medha_diag/wax100.log.
5. 100-WRITE RUN (diag_whitened_side_write.py --writes 100 --lr 0.1 --steps 200), seed 0:
   retention 0.817 = mean at-write 0.817 (ZERO forgetting of any written fact: every written fact's probes are in the
   bank); bg_in 1.000 (exact); bg_out 0.867 (held-out background facts outside the bank: -13.3 pts, leak grows with
   writes: -4.7 at 20); reading 1.000; bank max|dlogit| = 0.0; 670 side slots (6.7/fact, +86K params).
   Plasticity declines with crowding: at-write 0.95 (writes 1-20), .82, .80, .77, .75 (81-100). EOS offset uncoverable in
   ~40% of writes; at-write when coverable 1.0 -> 0.83.
   Compare coordinator 40-write numbers: dream-sparse+replay .63/bg .59, dream-lora+replay .80/.80.
   Remaining failures = (i) leak to inputs NOT in the bank, (ii) plasticity loss by crowding (thresholds rise as bank grows).
Running: held-out-template generalisation (train templates 0,1; eval template 2), 60 writes -> /tmp/medha_diag/wax_heldout.log

Prior-art for the repaired mechanism ("separate whitened address + exact bank-set radius"):
- REP, "Keys to Robust Edits" (Yan et al., ACL 2025, https://aclanthology.org/2025.acl-long.1099v2.pdf): native keys of
  locate-then-edit CANNOT be both robust and specific (whitened similarity of rephrased subjects < 0.4; unrelated subjects
  collide); fix = Robust Edit Pathway: per-token gate + projection that SEPARATES editing keys from native representations,
  trained with aggregation loss on whitened similarity. CLOSEST to the repair (separate address space). Gap: no exact
  certificate, no per-position slots, dense editing not memory layer.
- ROME/MEMIT use whitened keys (C^-1 k) — whitening itself is standard (2202.05262, 2210.07229 — ids from memory).
- GRACE 2211.11031: codebook + deferral radius on raw activations; radius adapted on conflicts, not certified vs a bank.
- WISE 2405.14768 side memory + activation-based router; MEMOIR 2506.07899 centres activations by irrelevant-prompt mean.
- UltraEdit 2505.14679, REPAIR 2510.01879, UniAdapt 2410.00454: lifelong editors; no exact bank certificate (abstract-level).
=> Repaired EDN = GRACE-style hard-radius codebook + REP/MEMIT-style whitened separate address + EXACT radius certificate
   against a stored preserved-query bank, per answer position, inside a native memory layer. The certificate part is new
   (no paper found); the address part is not.
6. HELD-OUT TEMPLATE (train templates 0,1 only; template 2 never trained, never in bank), 60 writes:
   retention (trained) 0.850 = at-write; HELD-OUT TEMPLATE 0.833; bg_in 1.000; bg_out 0.910; reading 1.000; drift 0.0;
   320 side slots. => centroid keys in the whitened address generalise to an unseen paraphrase template.
Running: 100 writes with 300 "dream siblings" (random unseen keys x 3 templates, answered by the frozen original model)
added to the bank -> /tmp/medha_diag/wax100_sib.log (tests whether certified radii vs dreams stop the held-out leak).

---------------------------------------------------------------------------------------------------------------
Coordinator/user request: diversify beyond editing/memory layers. One round per field. "(opened)" = page fetched;
"(search)" = seen in search results only; "(memory)" = id from my own knowledge, not verified this session.

## Round 5 — Neuroscience / complementary learning systems
- Kumaran, Hassabis, McClelland 2016, TiCS, "What learning systems do intelligent agents need? CLS theory updated"
  (opened: https://web.stanford.edu/~jlmcc/papers/KumaranHassabisMcClelland16FinalMS.pdf): schema-CONSISTENT info can be
  learned fast in cortex without disruption; inconsistent info needs slow interleaving; replay can be biased toward
  surprising/significant events. Takeaway: keep fast, isolated hippocampal-like store (side slots) + let sleep decide what
  to integrate; our FactWorld facts are schema-inconsistent (random values) -> isolation, not integration, is right.
- McClelland, McNaughton, O'Reilly 1995 Psych Rev (CLS) (memory, no arXiv): interleaved replay prevents interference in cortex.
- Josselyn & Frankland 2018, "Memory Allocation: Mechanisms and Function", Annu Rev Neurosci (search: PubMed 29709212;
  content from memory): neurons with higher CREB/excitability at encoding win allocation; memories close in time
  co-allocate (linking), distant ones separate. Takeaway: allocation by AVAILABILITY, not input match = our appended-slot
  rule; suggests time-linked co-allocation as an option for related facts.
- DG pattern separation: Santoro 2013 Front Behav Neurosci "Reassessing pattern separation in the DG" (opened:
  https://pmc.ncbi.nlm.nih.gov/articles/PMC3726960): DG orthogonalises/decorrelates inputs before CA3 (Marr, Rolls,
  Treves); expansion + sparse coding. Takeaway: our measured fix (whitening the read query before addressing new slots)
  IS a decorrelation stage; validated empirically (raw margins -0.6..-0.96 -> admissible).
- Synaptic tagging & capture: Luboeinski & Tetzlaff 2021, "Memory consolidation and improvement by STC in recurrent
  networks" (search: https://pmc.ncbi.nlm.nih.gov/articles/PMC7977149). Takeaway: two-stage (tag, later capture) = write to
  side slots now, consolidate later; no direct fix for collisions.
- Sleep replay: Tadros, Krishnan, Ramyaa, Bazhenov 2022 Nat Commun "Sleep-like unsupervised replay reduces catastrophic
  forgetting in ANNs" (search: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9755223/). Takeaway: offline, self-generated
  activity can protect old tasks -> motivates "dream siblings" certifying radii against self-generated inputs.
- Reconsolidation: Nader, Schafe, LeDoux 2000 Nature (memory): retrieval makes memory labile -> bank release on supersession.

## Round 6 — Classical continual learning
- Dohare et al., "Loss of plasticity in deep continual learning", Nature 632 (2024) (opened arXiv 2306.13812): ImageNet
  binary tasks 89% -> 77% by task 2000; L2 + perturbation helps; continual backprop reinitialises a small fraction of
  less-used units. Takeaway: our crowding-driven plasticity loss (at-write .95 -> .75) is a different mechanism
  (address crowding, not dormant units) -> fix is radius/capacity management, not reinit.
- GPM, Saha et al. ICLR 2021 (search: arXiv 2103.09762): store old-task representation subspace (SVD), project gradients
  orthogonal. OGD (search: 1910.07104). Takeaway: GPM's "use directions old inputs do not occupy" = whitening's effect on
  the address; variant: project q onto the complement of the bank's top-r principal subspace instead of full ZCA.
- HAT, Serra et al. ICML 2018 (search: 1801.01423); PackNet (memory: 1711.05769); Progressive Nets (memory: 1606.04671):
  parameter isolation with exact protection for TASKS. Takeaway: our certificate is the per-query analogue.
- EWC 1612.00796, SI 1703.04200, MAS 1711.09601, GEM 1706.08840, A-GEM 1812.00420, DER++ 2004.07211 (all memory):
  regularisation/replay; STOC theory 2605.10640 says regularisation only slows forgetting. Not adopted.
- Zyphra 2606.24752 (opened, see Round 3) plasticity loss in GPTs; Ren et al. 2609.33620 (opened) collision vs erosion.

## Round 7 — Associative-memory theory
- Ramsauer et al. 2020 "Hopfield Networks is All You Need" (opened abs 2008.02217): exponential capacity, one-step
  retrieval; metastable states average subsets of patterns (from memory: arise when patterns are not well separated).
  Takeaway: same-kind facts = poorly separated patterns -> blended/intruding retrieval; cure is separation (whitening) or
  sharper beta.
- Krotov & Hopfield 2016 dense associative memory (memory: 1606.01164).
- Bietti et al. 2023 "Birth of a Transformer: a memory viewpoint" (search: 2306.00802): weight matrices act as associative
  memories of outer products of near-orthogonal embeddings. Cabannes, Dohmatob, Bietti ICLR 2024 "Scaling laws for
  associative memories" (opened abs 2310.02984). Takeaway: interference depends on embedding (key) geometry; our raw keys are
  far from orthogonal (cos 0.8-0.999), whitened ones are near-orthogonal enough to certify.
- Bricken et al. 2023 "SDM is a continual learner" (opened abs 2303.11934): Top-K SDM MLP continual learning w/o replay.
- Kanerva SDM (1988, memory): capacity requires random, well-spread addresses.

## Round 8 — Test-time learning / fast weights
- Schlag, Irie, Schmidhuber 2021 "Linear Transformers are secretly fast weight programmers" (opened 2102.11174v3): with
  d_dot-dim keys there can be at most d_dot orthogonal keys; "storing more than d_dot associations will result in a retrieval
  error" (errors from 60 assoc. at d=64); delta rule "learns to correct the current key to value association".
  Takeaway: additive writes into shared slots = linear-attention failure; our side memory avoids it by allocation + hard
  gate (capacity = #slots, not d).
- TTT layers (search: 2407.04620), Titans (2501.00663), ATLAS (search: 2505.23735, ICML 2026). "What should Titans forget?"
  (NeurIPS 2026, opened https://neurips.cc/virtual/2026/180037): two of three memory layers clear nearly every chunk;
  learned forgetting = timescale, not content selection. Takeaway: TTT memories are short-term; not a long-term store.
- Larimar 2403.11901 (search), FwPKM 2601.00671 (opened abs). Gated DeltaNet (memory: 2412.06464).

## Round 9 — MoE routing / continual MoE
- Hash Layers, Roller et al. NeurIPS 2021 (search: 2106.04426): fixed hash routing competitive with learned routing.
  Takeaway: deterministic, content-independent addressing avoids router drift but cannot generalise to paraphrases;
  Ordo-M (alphaXiv) and EngramEdit 2610.10533 are the knowledge-update versions.
- LLaVA-DyMoE 2603.27481 (opened, Round 1b): routing drift = old tokens routed to new experts. Our bank certificate is the
  exact cure for routing drift on stored inputs.

## Round 10 — Industry / knowledge-injection practice
- Ovadia et al. "Fine-tuning or retrieval?" (search: 2312.05934, EMNLP 2024; content from memory): RAG beats unsupervised FT
  for new and existing knowledge; FT benefits from many paraphrases.
- Allen-Zhu & Li, Physics of LMs 3.1 (opened abs 2309.14316): knowledge is extractable only if augmented (paraphrase,
  shuffling); otherwise memorised but 0% extractable; with augmentation it is linearly encoded at ENTITY-NAME tokens.
  Part 3.3 (opened abs 2404.05405): ~2 bits/parameter. Takeaways: (1) capacity is not our bottleneck (1.2M params ~2.4
  Mbit vs ~400 facts x ~13 bits); (2) our pathway failure (writes at subject positions do not reach the answer) is the
  3.1 phenomenon: FactWorld pretraining has only 3 rigid templates, so the model never learned to READ attributes from the
  subject position -> subject-addressed writes need augmentation-rich pretraining.
- Gekhman et al. EMNLP 2024 (search: 2405.05904): new-knowledge examples are learned slowly and, once learned, increase
  hallucination. Kaplan et al. 2604.15574 (opened) same, cause = overlap interference.

## Round 11 — Model merging / task arithmetic
- TIES (memory: 2306.01708), DARE (memory: 2311.03099), model soups (memory: 2203.05482): sign conflicts and redundant
  deltas cause merge interference.
- PS-LoRA "Resolving conflicts in lifelong learning via aligning updates in subspaces" (opened html 2512.08960): magnitude +
  sign-alignment loss, max-magnitude merge; opposite-sign updates 22.3% -> 2.17%.
- "Audit Before You Merge" 2611.10684 (opened): naive LoRA merging drops GSM8K 10.5, HumanEval 18.3 (Llama-3.1-8B); task
  arithmetic at 0.5 within 1 s.e.; near-zero adapters inflate measured interference ~10 pts.
  Takeaway: merge-per-write (O'Neill, Base Labs) inherits these conflicts; side slots never merge, so this failure is avoided
  by construction (and deleting a write = deleting its slots, cf. Base Labs "deleting the newer fact restores the old").

## Round 12 — final CPS checks
- Answer-region whitening variant, 40 writes: retention .900 = at-write, bg_in 1.000, bg_out .937, drift 0, 245 slots;
  + 300 siblings: .800 / 1.000 / .977. vs all-position whitening first-40 at-write .883 -> no material difference.
- Extra kill-searches: "certified locality model editing provable guarantee" -> Certified Mechanistic Edits 2610.03502
  (opened: SMT/CROWN certificates over input regions for small nets, skill removal), BalancEdit 2505.01343 (search);
  "lifelong editing exact preservation ... hard gate side memory whitened keys" -> EVK 2602.01977 (opened: embedding-
  perturbation neighbourhoods + KL), Soft RLS 2601.15686 (search), "Lifelong normalization" 2605.11836 (search), Frozen-12B
  verified store 2607.23806 (opened: proprietary verified-method memory; exact content addressing; approx matcher wrong
  94.3% on 4,500 items), and "Decoupled Knowledge Retrieval and Compact Memory Enable Reliable Lifelong Model Editing"
  2611.25861 — COULD NOT READ (rate limited x3). Must be checked before claiming novelty of the separate address.
- Final ranking written to LEADS.md: 1 CPS (meets a-d), 2 pathway pretraining (a,c,d; thin margin), 3 SST (near-miss).

---------------------------------------------------------------------------------------------------------------
# Phase 2 (coordinator: CPS now in main code — targets/certified.py, cortex/memory/side_slots.py; protocol B seed 0
# cps-sft 100 writes: retention .983 = at-write, held-out bg .92, reading 1.00; cps-dream 40 writes .97/.97;
# torch.equal bit-identity proven in tests). Open problems: prior art, bank scaling, held-out leak, paraphrase, distillation.

## Round 13 — unread prior art and REP comparison
- BiSpace, "Decoupled Knowledge Retrieval and Compact Memory Enable Reliable Lifelong Model Editing" (Che, Wang, Guoyi, Wu,
  Ran, Xu; arXiv 2611.25861, 19 Nov 2026; read via alphaXiv https://www.alphaxiv.org/abs/2611.25861): keys from a FROZEN
  EXTERNAL Sentence-Transformer, centred by running mean of edit keys + renormalised (not whitened); one-step damped Hopfield
  retrieval; THRESHOLD GATE (no edit if best match < threshold); sparse value injected at the LAST PROMPT TOKEN (random
  fraction of dims); 16K edits; ZsRE 99.21 / WikiBigEdit 97.23 / CounterFact 81.38 at 10K (LLaMA-3.1-8B); NO formal guarantee,
  locality measured empirically. OVERLAP with CPS: separate centred address space + hard threshold gate (CPS's "separate
  address" is therefore NOT novel). DIFFERENCES: threshold is global/heuristic not set from a preserved bank; address is an
  external encoder of the prompt, not the memory layer's own per-position queries; single-position injection (our pathway
  test says single-position writes fail in a frozen small model; works for them because LLaMA-8B reads the last prompt token).
- REP / "Keys to Robust Edits" (Yan et al. ACL 2025; arXiv html 2410.09338 opened): adapter on FFN down-proj KEYS
  k^ = f_gate(k) o f_proj(k) + k, inner dim 32, test-time gate threshold tau=0.9; trained ONLY on same-subject keys
  (L_agg on whitened sim k^T C^-1 k with UNCENTRED C=KK^T from Wikipedia + MSE consistency), NO negatives, NO guarantee;
  locality drops up to 92.5->76.4 (Qwen2 EMMET); single edits only, lifelong editing listed as unexplored.
  CPS vs REP: both separate edit addressing from native keys and use whitened geometry; REP CHANGES the key (dense adapter
  active on every token above gate) and widens for robustness; CPS ADDS gated slots, radius certified against a stored bank,
  sequential by design. REP's aggregation loss (pull same-subject variants together) is a candidate mechanism for Problem 4.
=> Novel residue of CPS after BiSpace+REP+GRACE+WISE: (i) bank-certified radius => bit-identical preserved set, composable
   over writes; (ii) per-answer-offset keys on the memory layer's own queries. Everything else is prior art.

## Round 14 — scaling the bank: sampled/conformal certificates, coresets, ANN guarantees
- Bates, Candès, Lei, Romano, Sesia, "Testing for outliers with conformal p-values" (opened 2104.08279; Ann Stat 2023):
  marginal validity P[p<=t]<=t under exchangeability; conditional on one calibration set the FPR ~ Beta(l, n+1-l) ->
  calibration-conditional version needs larger n. For CPS (theta = bank max, l=0): marginal leak per key <= 1/(N+1);
  conditional: with prob 1-d, leak <= 1-d^(1/N) ~ ln(1/d)/N.
- Also seen (search only): conformal anomaly detection variants 2402.16388; foundations 2411.11824.
- RaBitQ (search: 2405.12497, SIGMOD 2024): 1-bit-per-dim quantisation with a theoretical error bound for distance/inner
  product estimation. PQR-Search, "Per-Query Recall Guarantees for ANN in Dynamic Vector Databases" (opened 2611.07579):
  Pr[Recall(q)<tau] <= delta for EVERY query (randomness = internal random rotation, no distributional assumption),
  survives inserts/deletes; avg-recall-0.99 indexes leave 5-19% of in-distribution queries below 0.99 (up to 99.6% OOD);
  2.5x HNSW latency; 26x faster than FAISS exhaustive batch. => usable for "max cos over a 1e8-vector bank" with a
  per-key miss probability delta (adds K*delta to the leak bound). LEMP exact MIPS (ACM TODS) and Norm-Explicit
  Quantization 1911.04654 (search) as alternatives.
- MY EXPERIMENT (research/diag_conformal_bank.py; 1800 preserved sequences = 900 bg probes + 900 reading tasks; 600 test,
  N bank sampled from the rest; 500 candidate keys from 100 new facts):
      N     admit  K    per-key open x (N+1)   any-gate open   bound K/(N+1)
      75    0.86   428  0.74                   0.947           1.000
      150   0.82   408  0.64                   0.775           1.000
      300   0.78   390  0.53                   0.457           1.000
      600   0.74   372  0.49                   0.238           0.619
      1200  0.70   350  0.40                   0.103           0.291
  => conformal bound HOLDS (per-key x(N+1) = 0.40-0.74 <= 1) and is ~2-3x conservative; empirical law any-gate ~ 0.36 K/(N+1).
  Cost: admission falls ~0.04 per doubling of N (stricter radii = plasticity cost).
  CORESET (farthest-point sampling, sound theta = max_coreset + covering radius): covering radius 1.15 / 0.99 / 0.80 / 0.51
  for 64 / 256 / 1024 / 4096 of 23.6k vectors (whitened d=128) -> theta inflation >= 0.5 cosine => nothing admissible.
  KILLED: sound coresets in whitened high-dim space. Sketches (count-min etc.) answer frequency, not max-inner-product -> N/A.

## Round 15 — held-out leak: radius setting in editing and OOD detection
- GRACE 2211.11031 (opened v4 pdf): eps_init hyperparameter (0.5 zsRE, 1.0 SCOTUS); expand on same label, split to d_min/2 on
  conflict; "Larger eps_init values also lead to better generalization" but TRR/ERR (retention on unrelated) drop;
  small eps -> ~600 keys / 1000 edits, large -> ~200. => same generalisation-vs-locality dial as CPS delta; GRACE has no
  preserved-set calibration.
- SERAC 2206.06520 (search): scope classifier decides in-scope, then a counterfactual model answers.
- OOD radius calibration: kNN OOD (Sun et al. 2022, memory: 2204.06507), Mahalanobis (Lee et al. 2018, memory: 1807.03888)
  set thresholds at a TPR quantile of in-distribution data = the same max/quantile rule; conformal (Round 14) is the
  finite-sample version.

## Round 16 — paraphrase generalisation: conjunctive subject x offset gates (MY EXPERIMENT)
research/diag_conjunctive_gate.py (N=600 bank seqs, keys fitted on templates 0,1, template 2 unseen, 600 held-out
preserved seqs; 28/100 facts fully admitted by the strict all-offsets centroid rule):
  plain CPS:                       held-out-template full coverage 0.82, held-out preserved seqs with any gate open 0.082
  conjunctive (offset gates 1..4 open only after the fact's answer-start "subject" gate opened in the same sequence;
  their radii certified only against bank sequences that opened it; floor 0.8):  coverage 1.00, leak 0.015
  (floor 0.9: coverage 0.71; floors 0.6-0.8 identical 1.00 / 0.015).
=> 5.5x less leak AND full paraphrase coverage; exactness on the bank is kept (each bank sequence either never opens the
   subject gate or is checked conditionally). Leak now = subject-gate leak only (K_eff = 1 key per fact).
Prior art: SERAC scope classifier 2206.06520, BiSpace prompt-level key 2611.25861, MEMOIR prompt-level mask 2506.07899
(two-stage / scope gating exists); REP aggregation loss (pull same-subject keys together) 2410.09338. Not found:
conditional certification of the second-stage radius against a preserved bank.

## Round 17 — distillation into gated slots
- O'Neill v3 2607.11020v3: SFT-varied 46% > on-policy reverse-KL 31% / forward 27% > off-policy 13% (20 writes).
- APD 2611.00852 (opened, Round 2): OPD under-injects document knowledge (reverse KL weak on unlikely tokens, coverage falls
  with length). "Supervision fidelity decay" 2605.30833 (opened): teacher signal degrades on student-drifted prefixes.
- Mechanism specific to CPS: a gated slot only receives gradient at positions whose address clears its radius; on-policy
  continuations that leave the teacher path produce addresses that open no gate (no gradient) or open a gate at the wrong
  offset. Coordinator: cps-sft .983 (100 writes, seed 0) vs cps-dream .97 (40 writes, seed 99).
=> Recommend teacher-forced targets for VALUES (CE or forward-KL on teacher paths); use on-policy samples only to ADD KEYS
   (cover the student's own likely continuations) and as an audit.

## Round 18 — diverse fields (brief)
- Engram allocation (Josselyn & Frankland 2018, PubMed 29709212): co-allocation of memories close in time = sharing a
  subject gate across related facts (one subject gate, many offset gates) — matches the conjunctive design.
- Open-set recognition / OOD: threshold at in-distribution quantile (Round 15). ANN guarantees: PQR-Search (Round 14).
