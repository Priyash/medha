"""Discovery: an AlphaEvolve-style loop in which an open LLM proposes search programs and an exact scorer judges them.

    problem.py    the Problem interface (exact scorer, records, prompt block) and the Score it returns
    problems/     one module per problem family; problems.get("6.2")

Design and registration: research/DISCOVERY_PLAN.md.
"""
