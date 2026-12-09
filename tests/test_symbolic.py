"""The symbolic library: mined from the search's certified programs, admitted by the search, used by the search.

On 8 Dec the library stayed empty: its only source was the LLM (73 of 86 proposals were aliases), admission
measured only the LLM, and helpers longer than 2 steps could never reach the search. CPU replay with a null LLM,
honest depth, 3 seeds x 20 cycles: the search alone plateaus at reach 4; with this library, 8 / 5 / 9.
"""

from medha.compounding import CACRun
from medha.compounding.backends import Completion, LLMBackend
from medha.compounding.depth import FunctionTable, run_fast
from medha.compounding.dsl import Step, Task
from medha.compounding.presets import configure
from medha.compounding.sandbox import Executor, static_check
from medha.compounding.search_channel import SearchChannel
from medha.compounding.symbolic import (
    SearchAdmission,
    expand,
    heldout_gain,
    macro_code,
    macro_name,
    mine_chunks,
    parse_step,
)

INPUTS = [[3, 1, 2, 2, 8], [5, 5, 0, 9, 4], [1, 2, 3, 4, 5, 6], [7, 0, 7, 1, 4, 2], [9, 8, 1], [2, 6, 4, 0, 1]]


def task_of(names) -> Task:
    steps = [parse_step(n) for n in names]
    pairs = [(xs, run_fast(steps, xs)) for xs in INPUTS]
    return Task("t", tuple(steps), pairs[:4], pairs[4:])


def test_mining_finds_the_repeated_chunk_and_its_normal_form():
    rep = ("sort", "square", "cumsum")
    progs = [rep + ("add(1)",), ("take(3)",) + rep, rep + rep, ("reverse",) + rep + ("keep_odd",)]
    chunks = mine_chunks(progs, k=3, table=FunctionTable(3))
    assert rep in chunks
    # a chunk that collapses is replaced by its shortest form, and dropped if that is one step
    collapsing = [("reverse", "reverse", "sort", "square")] * 3
    out = mine_chunks(collapsing, k=5, table=FunctionTable(3))
    assert ("reverse", "reverse") not in out and all(c[:2] != ("reverse", "reverse") for c in out)
    assert ("sort", "square") in out
    assert mine_chunks(progs, k=3, known=[rep], table=FunctionTable(3)).count(rep) == 0


def test_macro_code_is_valid_and_computes_its_chunk():
    chunk = ("dedupe", "sort", "square", "take(3)")
    name = macro_name(chunk)
    assert name.isidentifier() and name != macro_name(chunk[:3])
    code = macro_code(name, chunk)
    probe = f"{code}\ndef solve(xs):\n    return {name}(xs)\n"
    assert static_check(probe) == ""
    out = Executor().run(probe, INPUTS)
    assert out == [run_fast([parse_step(s) for s in chunk], xs) for xs in INPUTS]


def test_search_admission_admits_a_macro_that_extends_reach_and_rejects_noise():
    ch = SearchChannel(depth=4, budget=600, window=0)
    rep = ("cumsum", "square", "sort")
    deep = [task_of(rep + rep), task_of(rep + ("reverse",) + rep)]          # 6-7 steps: beyond depth 4 alone
    adm = SearchAdmission(ch)
    base = adm.baseline(deep)
    assert base[0] == 0
    good = adm.decide("m_good", ch.make_symbol("m_good", rep), deep, base)
    assert good.admitted and good.evidence["solved"] > 0 and good.evidence["uses"] > 0
    noise = adm.decide("m_noise", ch.make_symbol("m_noise", ("keep_gt(6)", "take(2)")), deep, base)
    assert not noise.admitted
    assert adm.evals > 0
    assert heldout_gain(rep, [rep + ("add(1)",), rep]) == 2 * 2 - 3


def test_search_channel_hooks():
    ch = SearchChannel(window=0)
    for i in range(40):
        ch.record(("sort",) if i < 35 else ("reverse",))
    ch.refit()
    assert sum(ch.policy.counts["<s>"].values()) == 40                       # window 0 = every program
    ch.add_macro("m", ("sort", "square"))
    assert expand(("m", "add(1)"), ch.macros) == ("sort", "square", "add(1)")
    assert ch.used(("m", "add(1)", "m")) == ("m",)
    t = task_of(("sort", "square", "add(1)"))
    assert ch.verifies(("m", "add(1)"), t) and not ch.verifies(("add(1)",), t)
    cand = SearchChannel.make_symbol("cand", ("sort", "square"))
    assert ch.verifies(("cand", "add(1)"), t, {"cand": cand})


class NullBackend(LLMBackend):
    """An LLM that never writes a usable solve(): the 8 Dec model solved 1 of 519 tasks."""
    name = "null"

    def generate(self, prompt, n, max_tokens, temperature):
        return [Completion("", len(prompt) // 4, 50) for _ in range(n)]


def _small(cycles=6):
    cfg = configure("kaggle", all_leads=True, open_ended=True)
    cfg.cycles, cfg.train_per_cycle, cfg.sealed_per_cycle, cfg.frontier_probe, cfg.depth_cap = cycles, 16, 8, 3, 4
    return cfg


def test_the_loop_builds_a_symbolic_library_the_search_uses(tmp_path):
    cfg = _small(8)
    assert cfg.symbolic_mining and cfg.search_window == 0 and cfg.irreducible
    run = CACRun(cfg, "cac", 0, tmp_path, backend=NullBackend())
    rec = run.run(log=lambda *_: None)
    sym = [d for c in rec["cycles"] for d in c["decisions"] if d.get("source") == "symbolic"]
    assert sym and any(d["admitted"] for d in sym)
    assert set(run.channel.macros) <= set(run.library.entries)               # pruned entries leave the search
    assert any(c["admission_evals"] > 0 for c in rec["cycles"])
    assert sum(e["uses"] for e in rec["library"].values()) > 0               # the reuse audit sees search use
    matched = CACRun(cfg, "matched", 0, tmp_path, backend=NullBackend(), match_to=rec).run(log=lambda *_: None)
    budgets = [c["sealed_search_budget"] for c in matched["cycles"]]
    assert any(b and b > cfg.search_budget for b in budgets)                 # compute-matched in evaluations too


def test_an_llm_helper_of_any_length_reaches_the_search(tmp_path):
    cfg = _small(1)
    run = CACRun(cfg, "cac", 0, tmp_path, backend=NullBackend())
    src = "def tri(xs):\n    xs = sorted(xs)\n    xs = [x * x for x in xs]\n    return [sum(xs[:i + 1]) for i in range(len(xs))]\n"
    chunk = run._chunk_of_helper("tri", src)
    assert chunk is not None and len(chunk) == 3                             # the old fingerprint stopped at 2
    assert all(isinstance(s, Step) for s in chunk)
    expected = [parse_step(s) for s in ("sort", "square", "cumsum")]        # a shortest witness of the same function
    assert all(run_fast(chunk, xs) == run_fast(expected, xs) for xs in INPUTS)


def test_hierarchical_mining_composes_macros_beyond_the_flat_length_cap():
    from medha.compounding.symbolic import mine_token_chunks
    a = ("sort", "square", "cumsum", "add(1)", "mul(2)", "reverse", "add(3)")          # 7 steps
    b = ("dedupe", "keep_odd", "cumsum", "mul(3)", "take(4)", "add(2)", "reverse")    # 7 steps
    bodies = {"ma": a, "mb": b}
    progs = [("ma", "mb"), ("ma", "mb", "sort"), ("add(1)", "ma", "mb"), ("ma", "add(5)")]
    out = mine_token_chunks(progs, bodies, k=4, table=FunctionTable(3))
    assert a + b in out and len(a + b) == 14 > 12                    # flat mining could never propose it
    assert mine_token_chunks(progs, bodies, k=4, known=[a + b]).count(a + b) == 0
    assert mine_token_chunks(progs, bodies, max_steps=10) == []      # length cap respected
    assert expand(("ma", "sort"), bodies) == a + ("sort",)          # bodies may be plain tuples


def test_pruned_macros_still_expand():
    ch = SearchChannel()
    ch.add_macro("m", ("sort", "square"))
    ch.remove_macro("m")
    t = task_of(("sort", "square", "add(1)"))
    assert [str(s) for s in ch.steps_of(("m", "add(1)"))] == ["sort", "square", "add(1)"]
    assert ch.verifies(("m", "add(1)"), t)


def test_frontier_resolve_learns_without_changing_how_reach_is_measured(tmp_path):
    cfg = _small(6)
    cfg.resolve_failed, cfg.hier_mining = True, True
    run = CACRun(cfg, "cac", 0, tmp_path, backend=NullBackend())
    rec = run.run(log=lambda *_: None)
    assert "resolved" in rec["cycles"][0]
    attempts = sum(len(v) for v in run.rates.values())
    assert attempts == cfg.train_per_cycle * cfg.cycles               # re-solves never enter the solve rates
    trained = sum(c["train_solved"] for c in rec["cycles"])
    assert len(rec["verified"]) == trained + sum(c["resolved"] for c in rec["cycles"])


def test_search_wake_amplification_leaves_sealed_and_probe_at_the_normal_budget(tmp_path):
    cfg = _small(2)
    cfg.search_wake_mult = 4
    run = CACRun(cfg, "cac", 0, tmp_path, backend=NullBackend())
    seen = []
    orig = run.channel.solve

    def spy(task, budget=None, learn=False):
        seen.append((learn, budget))
        return orig(task, budget, learn)
    run.channel.solve = spy
    run.run(log=lambda *_: None)
    assert {b for learn, b in seen if learn} == {4 * cfg.search_budget}       # wake: amplified
    assert {b for learn, b in seen if not learn} <= {None}                     # sealed and probe: the deployed budget
