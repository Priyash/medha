# Digest: Deliège & Van Droogenbroeck, "Pretraining and TTT Budgets Matter for ARC"
Refs: ARC_TEST_TIME_TRAINING_ML.txt:LINE. Skipped: 655-745 (references).

## 1. What was done
- VARC (ViT 18M) and TRM (recursive 7M), ARC-AGI-1, 400 tasks, inductive, per-task TTT then reset (:123, :299-304).
- Budget B = demos x variants x presentations per variant (:235).
- 5 pretrain configs x 4 TTT configs per model (:277, :288, :299).
- Variants are whole-task rotations/flips/color maps, inverted and majority-voted into pass@2 (:226-232, :346-351).
- One run per cell, no seeds (:505).

## 2. Numbers that matter
- TTT configs: V in {51, 1001} x B in {15.3k, 300.3k}, D=3, so about 5.1k vs 100.1k presentations per pair (:288-291). Pretrain: V {51, 1001} x B {40M, 130M}, no RE-ARC (:274-277).
- TTT B 15k to 300k: improved 10/10 for both models (:425); median +6.13 VARC, +5.38 TRM (:416). Pretrained, V=51, 40M: VARC 34.88 to 39.37, TRM 28.00 to 33.00 (:565, :573).
- TTT V 51 to 1001: VARC 3/10 (median -0.37), TRM 9/10 (+0.82) (:431, :460-462). Oracle rose with V (TRM +5.00 to +14.13, VARC +1.63 to +3.88) but VARC pass@2 did not (:463-470).
- Pretraining: all 16 TRM cells beat scratch, best 19.63 to 37.50. VARC best 35.50 to 40.00 (:475-481).
- Pretrain B 40M to 130M: TRM 8/8, VARC 4/8. Pretrain V 51 to 1001: VARC 0/8, TRM 5/8 (:482-486).
- Cost (A100, 400 tasks): low-B TTT 9.8-18.3 GPU-h, high-B 149-198 GPU-h (:493-496, :633-640). About 15x time for 20x B. TTT is 76% of 4,904 GPU-h (:621, :647).

## 3. What failed or did not help
- Scratch, V=1001, B=15k (about 5 presentations per variant): VARC 16.13, TRM 1.87 (:411-413, :564, :572).
- TRM scratch 51/15k: 2.38 (:572).
- More TTT variants did not reliably help VARC pass@2; more pretrain variants hurt it (:460-462, :485).
- More pretrain samples helped VARC only 4/8 (:483).

## 4. What they do that we do not
- Vary presentations and variants independently at matched budgets, across two model families.
- Vote across many inverse-transformed variants. They report oracle with pass@1 and pass@2 (:351, :463-470).
- Report compute per budget.
- TTT budgets of 5k-100k presentations per pair.

## 5. Limits and weak support
- Authors: single run per cell, so small gaps are uncertain; ARC-AGI-1 only; no architecture ranking (:504-510).
- My estimate, not theirs: SE is about 2.4 points at n=400, p=0.35. Variant and pretraining effects under 2-3 points are noise. The TTT-B effect (4-8 points on the pretrained rows) and the scratch/pretrained gap are clear.
- There is no pretrained-without-TTT row, so TTT's gain over the pretrained model alone is not measured.
- Transfers: B=D*V*P; presentations per pair is the lever that always helped; voting over variants raises oracle more than pass@2; pretrained init avoids the 1001/15k collapse.
- Does not transfer: absolute counts (small full-weight models, not LoRA on a 4B LLM); geometric/color variants (we have no rule-preserving list augmentations; LOO gives V=4, D=3); grid outputs vs our exact-match list outputs.

## 6. Testable implications
1. Our pilot probably under-budgeted presentations, not variants. Check: compute the pilot's D x V x P, then rerun 30 tasks at P x1, x10, x50 (V fixed) and plot held-pair accuracy against P. Stop at the plateau. Expect near-linear time.
2. Variants pay only with voting and enough P per variant. Check: majority vote over LOO adapters vs one adapter; log oracle and pass@1 together. Keep P at least tens per variant (their P of about 5 failed from scratch).
3. Bring TTT back, as a budget-gated arm. Run it on the base model and on the self-play checkpoint, with a no-TTT row (they lack one). Use the P sweep above, at least 60 tasks and 3 seeds. Keep it only if the plateau gain beats about 3 points per GPU-hour spent.
