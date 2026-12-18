"""The RL-science toolkit: does RL teach new skills or only sharpen? (research/RL_SCIENCE_PLAN.md)

    tasksets   train / held-out-composition evaluation splits of the list-program world, deterministic by seed
    passk      pass@k (k = 1..n) with exact verifiers for any LLMBackend, resumable; base-vs-trained comparison + verdict
    train      the GRPO loop over the train split, for core.rl.GRPOTrainer (PyTorch) or core.mlx_backend.MLXGRPOTrainer
    remote     an LLMBackend over any running OpenAI-compatible server (vLLM, mlx_lm.server)
    rung       the argv a GPU runner executes (medha.compute.plan.Step-style), and the study's arms

The run script is scripts/run/run_rlscience.py (train | passk | compare | pipeline).
"""
