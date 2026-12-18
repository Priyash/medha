"""The discovery loop as a LangGraph StateGraph: the same nodes as loop.Loop, wired as a graph.

    select -> prompt -> propose -> check -> evaluate -> archive -> promote -> reflect -> reset -> (done? END : select)

Each graph node is a thin wrapper that calls the matching Loop.node_* method on the shared state, so the plain driver
(Loop.run) and this graph give identical runs (tests/test_discovery_graph.py checks it). The graph is the place to grow
the agent: conditional edges (for example re-prompting a failed proposal with its error), fan-out to several model pools,
human-in-the-loop interrupts, and MCP tools through LangChain's adapters.

Needs `langgraph` (the [discovery] extra). Apple's internal package mirror does not carry it, so on a corporate Mac this
module imports only where it is installed (GitHub CI, Kaggle, Colab).
"""

from __future__ import annotations

from typing import Any, TypedDict

from .loop import Loop
from .state import RunState

NODES = ("select", "prompt", "propose", "check", "evaluate", "archive", "promote", "reflect", "reset")


class GraphState(TypedDict, total=False):
    run: Any          # the RunState (one object, updated in place by every node)
    kids: list        # the generation's children in flight
    results: list     # (child, evaluation) pairs


def build(loop: Loop, save_to=None, log=print):
    """A compiled LangGraph app for `loop`. invoke({"run": state}) runs until loop.done(state)."""
    from langgraph.graph import END, START, StateGraph

    def select(s):
        return {"kids": loop.node_select(s["run"])}

    def prompt(s):
        return {"kids": loop.node_prompt(s["run"], s["kids"])}

    def propose(s):
        return {"kids": loop.node_propose(s["run"], s["kids"])}

    def check(s):
        return {"kids": loop.node_check(s["run"], s["kids"])}

    def evaluate(s):
        return {"results": loop.node_evaluate(s["run"], s["kids"])}

    def archive(s):
        return {"run": loop.node_archive(s["run"], s["results"]), "kids": [], "results": []}

    def promote(s):
        return {"run": loop.node_promote(s["run"])}

    def reflect(s):
        return {"run": loop.node_reflect(s["run"])}

    def reset(s):
        st = loop.node_reset(s["run"])
        if save_to:
            st.save(save_to)
        log(f"[discovery/graph] generation {st.generation}: best {st.best_value:.6g}, {st.ledger.llm_calls} LLM calls")
        return {"run": st}

    g = StateGraph(GraphState)
    for name, fn in zip(NODES, (select, prompt, propose, check, evaluate, archive, promote, reflect, reset)):
        g.add_node(name, fn)
    g.add_edge(START, "select")
    for a, b in zip(NODES, NODES[1:]):
        g.add_edge(a, b)
    g.add_conditional_edges("reset", lambda s: END if loop.done(s["run"]) else "select", {END: END, "select": "select"})
    return g.compile()


def run(loop: Loop, state: RunState | None = None, save_to=None, log=print) -> RunState:
    """Loop.run, driven by LangGraph."""
    st = state or loop.init()
    if loop.done(st):
        return st
    app = build(loop, save_to=save_to, log=log)
    limit = len(NODES) * (loop.cfg.generations - st.generation + 1) + 10
    return app.invoke({"run": st, "kids": [], "results": []}, config={"recursion_limit": limit})["run"]


__all__ = ["build", "run", "NODES", "GraphState"]
