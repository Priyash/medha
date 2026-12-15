# STP digest (Dong & Ma, arXiv 2502.00212v4). Refs are stp_ML.txt:LINE

## 1. What was done
- One LLM is conjecturer and prover; the conjecturer sees a seed theorem, its proof and a used lemma, and writes a related conjecture (:80-83, :188-197).
- The prover samples K proofs per unproved statement or conjecture; Lean/Isabelle verifies (:211-213).
- The conjecturer trains only on barely-provable, elegance-filtered, diversity-re-weighted conjectures (:222-254).
- The prover trains by expert iteration (EI) on a replay buffer (:257).

## 2. Numbers that matter
- Conjecturer window: empirical pass rate in (0, 1/4], K=32; the proof must use the seed lemma (:227-228, :312).
- Prover data: correct proofs with statement pass rate < 1/2 (:255-256); loss weight 1/(number of verified proofs), length penalty exp(-0.001 L) (:260-261, :311).
- Replay: last 3 iterations (:257). Refresh: retrain from base on all past proofs, reset buffer, interval unstated (:296-299). Final retrain: pass rate <= 1/4, at most 16 proofs each (:269-270).
- Conjectures capped at the number of unproved statements, a 50/50 compute split (:208-210). Input caps: lemma at most 0.1n, trivial lemma p=0.5 (:799-801, :815).
- Elegance: drop lowest 20% of min-proof-length/conjecture-length (:241-243). Re-weight weight cap 3; benchmark statements matched with weight 1, then 128 after iteration 24 (:1027-1028, :1053).
- Scale: Lean 48 iterations, 3.6M conjectures, 241M proofs, 51.3B tokens (:320-321); Isabelle 58 iterations (:426). TPU-v4 x32 nodes; proof generation 75% of wall-clock (:1097-1101). Batch 2048, lr 5e-5 (:310).
- Results: LeanWorkbook 28.5% vs EI 13.2% (:22-23); miniF2F-test 65.0% at pass@3200 (:367); PutnamBench 8/644 (:1143).
- Only ablation: final retrain without conjectures 58.3/17.4 vs 61.2/19.5 (miniF2F/ProofNet), +2.9/+2.1 (:1119-1120).
- Saturation: at 11.4% pass rate only 131 of 2.5M proofs on 79K unproved statements were correct (:436); at least 47% of conjectures were proved (:121). Optimized EI beats vanilla EI, still loses to STP (:1071-1073).

## 3. Failed or abandoned; failure modes
- Early mode collapse: conjectures mostly algebraic manipulation (:927-930); fixed by lemma-conditioning plus re-weighting (:931-934).
- Without the elegance filter, artificially hard conjectures with complicated goals (:241-242).
- Common lemmas dominate inputs (:799-801).
- Distribution shift makes training unstable (:267); a small buffer forgets SFT skills (:296-297).
- Lean verification cost 2x sampling wall-clock, so they added a time penalty (:284-286).

## 4. What they do that we do not
- Conjectures conditioned on a seed item plus a lemma the solution must use (stronger than our anchoring).
- Embedding-based Wasserstein re-weighting toward the real task distribution.
- Elegance/length filter and per-lemma input caps.
- Train only on tasks solved by a minority of samples, weighted by 1/count, with replay.
- Periodic refresh and a final retrain from base.
- K=32 samples (rate resolution 1/32; ours 1/8).
- Conjecturer updated by SFT on selected outputs, not RL.

## 5. Stated limits; weakly supported
- No limitations section. Admitted: many LeanWorkbook statements are unprovable (7 of 20 provable; ceiling 38.7-68.5%) (:332-335).
- Base model was already EI-trained on LeanWorkbook, miniF2F-valid, ProofNet-valid (:318-320); STP also trains on those valid sets (:280-281).
- Re-weighting, elegance filter, (0,1/4] window, replay size and refresh have NO ablation; only conjectures vs none.
- No seeds/variance on training curves; the headline metric is training-set coverage, which STP optimizes.

## 6. Testable implications for us
1. Proposer mode collapse. Check: bucket accepted tasks by list_functions family across updates 1-250 from existing logs; compute entropy per 50 updates. If it falls, add a per-family cap (their 0.1n analogue).
2. Band noise. 1-4 correct of 8 is a noisy estimate (they use 32). Check: re-sample about 100 in-band tasks at 32 answers; report the share truly in band. If low, widen the band or re-sample borderline tasks.
3. Minority-solved-only data with 1/count weighting. Check: offline on logged rollouts, compare task-difficulty histograms with and without dropping pass >= 0.5 tasks; run one cheap rerun only if the histograms differ materially.
