# results/ — run outputs (not tracked)

Everything a run writes lands here, and none of it is committed: results are artifacts, not source.

Where finished results live:
- GPU runs (Kaggle / Colab): the orphan branch `gpu-results` (`runs/<run-name>/`), written by the gpu-run workflow's collect step.
- Ladder and lead studies (GitHub runners): the orphan branches `ladder-results` and `lead-results`.
- Everything that was committed here before 14 Dec 2026 (the CAC simulator v2-v30, the c2_* and unboundedness_* sweeps,
  fact-stream and self-evolution runs): the tag `archive/pre-restructure-2026-12-14`, e.g.
  `git show archive/pre-restructure-2026-12-14:results/cac_scale_sim_v8/...` or `git worktree add /tmp/archive archive/pre-restructure-2026-12-14`.
