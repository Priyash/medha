# Notes for the authors on draft_system_v2.md (not for submission)

These notes accompany `research/paper/draft_system_v2.md`. Before v2.1 they were in its Appendix D and front matter.

## Provenance

- Supersedes `research/paper/draft_system.md` ("Sketch and Fit"); plan: `research/paper/draft_system_v2_plan.md`.
- Target: TMLR, with a 4-page Math-AI workshop cut later. The cut keeps:
  - Section 1, shortened;
  - Table 1;
  - Section 5.4 (Table 7);
  - Sections 6.2-6.4;
  - Box 1;
  - Protocol items 1-7 and 11.

  Setting 1 becomes one paragraph.
- Sources: `docs/results.html` §3; `research/PREREG_64bp.md`; `research/EXPERIMENTS.md`;
  `results/{push64b-32b,search64bp,basins64b,basins64b2,hunt62,hunt63,repro64b,verify64b}/`; and the 6.4bp code.
- The Section 5.4 matched-refinement and per-refinement numbers were computed for this draft from `history[].refined` in
  `results/push64b-32b/*/report.json`. They still need to be added to `scripts/paper/make_figures.py`.

## Inconsistencies found between sources (fix in the sources too)

1. **The control at generation 16.** `docs/results.html` §3.2.1 says "at generation 16 the control was at 1.45723.
   Per refinement the LLM is therefore ahead." In `results/push64b-32b/control/s11/report.json` the control is at
   1.4572266 through 15 refinements and at 1.4548561 after its 16th.
2. **The v2 draft's seed-12 error.** v2 matched seed 12 at 18 refinements, but it has 15 (generations 4, 8 and 16 had no
   refinement). Fixed in v2.1.
3. **32B control count.** results.html says "at most 1 of 89 valid"; report.json says beat_seed 0, valid 136.
4. **Denominators.** The 14B shares (19/96) use all children; the 32B shares in results.html (18 of 36) use valid
   children. The draft gives both.
5. **Run level.** The old draft's "3/3 against 0/3" counted seed-only runs, which cannot produce a seed-beating child.
   The informative count is 3/3 against 0/1 (p = 0.25).
6. **Pre-registration calibration.** The seed grade −1.4588470 (150,000 units) does not match the frozen cases, whose
   mean start is 1.4562572 (S-s21 seed grade −1.4562390). The 2e-6 floor therefore rests on an sd from an earlier case
   set. Measurement is pending.
7. **Headline value drift.**
   - The plan and commit b7a0fb8 say 1.4484682786.
   - `6.4b_medha_basin_n1200best_1000104_n2400.json` (modified, uncommitted) now holds 1.4484682103.
   - Newer untracked files hold 1.4484046488 (n = 2400) and 1.4483414347 (n = 4800), both in
     `results/verify64b/run.log`.
   - results.html §3.2.3 and the pre-registration still headline 1.4487828639.
8. **Standing corrections.** There were three (20 Dec; 21 Dec; 21 Dec late), not two. Two of them amended the
   pre-registration.
9. **Program counts in 6.4bp seed 21.** report.json says 144 children (M 17, R 14 beat the seed). state.json has 147
   programs: 2 island seeds plus 145 children, with generation 20 having 5 children, and M 18 and R 15 beat the seed.
   The draft uses state.json. 441 case evaluations = 147 × 3.
10. **Registered 14B run on 6.60.** The old draft says 1 of 72 children beat its parent;
    `results/pair14/L14/report.json` says 0.
11. **Seed grades differ across machines** in the 32B comparison (−1.4992231 on Kaggle, −1.4991748 on the Mac).
12. **Reviewer's `--proposal-quality` point.** The review said `--proposal-quality` adds a 0.995 pre-evaluation novelty
    filter in 6.4bp. `medha/discovery/loop.py` line 317 builds the filter only when `not cfg.graded`, so it is off in
    every graded run. The other quality options (feedback, tolerant diff, meta notes, prompt budget, substantive
    instruction) do apply to L.
13. **Replay.** The earlier non-replay of R-s21 used the run seed 21. With the case seed 6401 it replays bit for bit,
    in-process, in the sandbox, and from state.json program 25 (`results/repro64b/`). Update results.html §3.2.2, which
    still says "the cause is not yet known".
14. **Downloads-file time.** The coordinator's note reads "22 Dec 2026 ~23:51 on 21 Dec local time per file mtime".
    The draft uses 23:51 local on 21 Dec and marks it CHECK. b2_900004's run record has mtime 21 Dec 23:52:09 and
    seconds 1160.9, so the run started at about 23:33.
15. **Third verifier.** `research/verification/p64b_independent.py` exists, but no run log was found under `results/`.
    The claim that it confirms all 33 files comes from the coordinator; commit its log.
16. **32B median family grades (v2.2).** docs/results.html gives 1.4955 / 1.4963 / 1.5533 (LLM) and 1.5563 (control
    s11), method unknown. v2.2 recomputes every median the same way: the median over children with a finite grade in
    state.json. That gives LLM 1.4919 / 1.4935 / 1.5294 and controls 1.5520 / 1.5521 / 1.5590.
17. **Control n = 2400 push files** (`results/push64b-32b/control/s1{1,2,3}_n2400.json`) store R_b_float only, with no
    exact certificate field. The coordinator calls them certified. Run verify_6_4.py on them.
18. **Concurrent edit, 22 Dec ~22:00.** Another agent added a "Baselines in LLM-guided search (checked 22 Dec 2026)"
    paragraph to Section 8 and rewrote Appendix A item 13 (FunSearch SI and ELM checked). The older text is now stale
    and contradicts it: the "Work still to be checked" paragraph in Section 8, C1's "provisional until FunSearch and ELM
    have been checked", and reference [10]'s "[CHECK: not yet read]". v2.2 did not touch these, to avoid clobbering that
    agent's work.
