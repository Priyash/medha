"""Medha: verifier-driven machine learning with an exact checker as the only teacher.

  core/       shared machinery: the sandbox that runs and checks untrusted programs, LLM backends (HF, vLLM), the
              vLLM rollout server, GRPO, the statistics every verdict uses, the open-licence gate
  tasks/      the task world: list-program tasks with known ground truth (dsl.py), BIG-bench list_functions
              (benchmarks.py), the solver, the graded reward, judging on a fixed task set
  selfplay/   self-play study 1: the model proposes tasks, GRPO on the verifier's reward (research/UNBOUNDED.md 21-21e)
  compute/    what a GPU run costs and where it fits: model registry, memory planner (16-bit or NF4), cost model, the
              rungs (plan.py, studies.py) and the Kaggle / Colab / HF Jobs runners

Next (registered before code, after the paper digests): discovery/ (an AlphaEvolve-style search for programs a
checker scores) and rlscience/ (does RL teach new skills, or only sharpen old ones?). Earlier studies (CAC, CPS, CSE)
are in the tag archive/cac-cps-cse-2026-12-15.
"""

__version__ = "0.2.0"
