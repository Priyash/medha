"""The model gateway: every LLM call goes through it, and the router picks the model before the call.

LocalMesh's model contract, with the cloud rung removed: every model is an OpenAI-compatible endpoint served locally
(vLLM on a GPU job; Ollama or MLX on a Mac). Callers name a role ("propose", "reflect", "plan"), never a model.

    registry.py   Endpoint (alias, model id, URL, tier, relative cost) and the Registry of what is being served
    router.py     the policies that pick (endpoint, temperature) per call: rules by role and tier, or a UCB bandit whose
                  reward is improvement per unit of GPU cost
    gateway.py    Gateway.complete(role, prompts): route, call, fail over (retry, other endpoint, other tier, park),
                  enforce per-role budgets, and keep the ledger
"""
