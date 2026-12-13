"""Retirement and the retention audit (13 Dec; research/UNBOUNDED.md sections 13 and 14).

The 160-cycle run of the ladder with macros of macros climbed at a flat price to depth 51 and then stalled: 27 macros, 25 of them
unused for 20 cycles, and a search that tries the whole library at every node needed over 2,400 evaluations for a task that
costs 35 with the newest macro alone. A macro that no certified training program has used for `retire_after` cycles now leaves
the library; the audit says what that costs."""

from dataclasses import asdict

from medha.compounding.backends import NullBackend
from medha.compounding.leads import lead_config
from medha.compounding.library import Entry
from medha.compounding.loop import CACRun
from medha.compounding.symbolic import macro_code, macro_name


def _run(tmp_path, arm="ladder-w1-hier-retire", seed=1, cycles=4):
    return CACRun(lead_config(arm, cycles), "cac", seed, tmp_path, backend=NullBackend())


def _add(run, chunk, born):
    name = macro_name(chunk)
    run.library.add(Entry(name, macro_code(name, chunk), born, {"chunk": list(chunk)}))
    run.channel.add_macro(name, chunk)
    return name


def _diff(a, b):
    ca, cb = asdict(lead_config(a, 4)), asdict(lead_config(b, 4))
    return {k for k in ca if ca[k] != cb[k]}


def test_the_retirement_arms_are_their_controls_plus_retirement_and_nothing_else():
    for arm, window in (("ladder-w1-hier-retire", 8), ("ladder-w1-hier-retire4", 4), ("ladder-w1-hier-retire16", 16),
                        ("ladder-w1-retire", 8), ("ladder-w4-hier-retire", 8), ("iid-hier-retire", 8)):
        cfg = lead_config(arm, 4)
        assert cfg.retire_after == window and cfg.audit_every == 10 and cfg.conditioned_policy and cfg.search_topk == 12
    assert _diff("ladder-w1-hier-retire", "ladder-w1-hier-audit") == {"retire_after"}
    assert _diff("ladder-w1-hier-retire4", "ladder-w1-hier-audit") == {"retire_after"}
    assert _diff("ladder-w1-hier-retire16", "ladder-w1-hier-audit") == {"retire_after"}
    assert _diff("ladder-w4-hier-retire", "ladder-w4-hier-audit") == {"retire_after"}
    assert _diff("ladder-w1-hier-audit", "ladder-w1-hier-long") == {"audit_every"}
    assert _diff("ladder-w1-retire", "ladder-w1") == {"retire_after", "audit_every"}
    assert _diff("iid-hier-retire", "iid-hier") == {"retire_after", "audit_every"}
    assert _diff("ladder-w1-nk-audit", "ladder-w1-nk") == {"audit_every"}
    # nothing before 13 Dec retires or audits
    assert all(lead_config(a, 4).retire_after == 0 and lead_config(a, 4).audit_every == 0
               for a in ("ladder-w1", "ladder-w1-hier", "ladder-w1-hier-long", "iid-hier", "reference"))


def test_a_macro_nothing_used_for_the_window_leaves_the_library_and_the_search(tmp_path):
    run = _run(tmp_path)                                    # retire_after = 8
    old = _add(run, ("add(1)", "sort"), born=1)
    used = _add(run, ("add(2)", "sort"), born=1)
    young = _add(run, ("add(3)", "sort"), born=18)
    edge = _add(run, ("add(4)", "sort"), born=12)
    run._last_used[used] = 15
    gone = run._retire(20)
    assert gone == [old]                                    # edge: 20 - 12 = 8 is not more than 8 cycles of disuse
    assert set(run.channel.macros) == {used, young, edge} and set(run.library.entries) == {used, young, edge}
    assert ("remove", old, 20) in run.library.ledger
    assert old in run.channel.bodies                        # certified programs that name it can still be expanded
    assert run._retire(21) == [edge]                        # a cycle later the edge is over
    assert run._retire(24) == [used]                        # last used at 15: 24 - 15 = 9 cycles of disuse
    assert run._retire(26) == [] and run._retire(27) == [young]      # born at 18: 27 - 18 = 9
    assert not run.channel.macros and not run.library.entries


def test_retirement_is_off_unless_asked(tmp_path):
    run = _run(tmp_path, "ladder-w1-hier-audit")
    name = _add(run, ("add(1)", "sort"), born=1)
    assert run._retire(10_000) == [] and name in run.channel.macros and name in run.library.entries


def test_only_a_training_hit_keeps_a_macro_alive(tmp_path):
    run = _run(tmp_path)
    chunk = tuple(str(s) for s in run.train.lineages[0][:3])
    name = _add(run, chunk, born=1)
    run._cycle_now = 5
    task = run.train.task(3)                                # a ladder task of depth 3 is exactly these three steps
    assert run._search(task, learn=False) is not None and name not in run._last_used      # sealed, probe, audit: never
    assert run._search(task, learn=True) is not None and run._last_used[name] == 5
    assert run._retire(5 + run.cfg.retire_after) == [] and run._retire(5 + run.cfg.retire_after + 1) == [name]


def test_the_audit_is_off_the_books_and_leaves_no_trace_in_what_the_system_learns(tmp_path):
    run = _run(tmp_path, cycles=3)
    for c in (1, 2, 3):
        run.cycle(c)
    ch = run.channel
    before = (ch.evals, ch.step_evals, len(ch.certified), len(ch.hindsight), dict(run._last_used))
    out = run._audit(max(run.reach(), 3))
    assert out and all(n == run.cfg.audit_per and 0 <= s <= n for s, n in out.values())
    assert min(int(d) for d in out) == 1 and max(int(d) for d in out) <= max(run.reach(), 3)
    assert (ch.evals, ch.step_evals, len(ch.certified), len(ch.hindsight), dict(run._last_used)) == before
    assert CACRun(lead_config("ladder-w1-hier-long", 3), "cac", 1, tmp_path / "b", backend=NullBackend())._audit(5) == {}


def test_the_counters_say_how_many_primitive_steps_a_search_ran(tmp_path):
    run = _run(tmp_path)
    chunk = tuple(str(s) for s in run.train.lineages[0][:3])
    _add(run, chunk, born=1)
    e0, s0 = run.channel.evals, run.channel.step_evals
    run.channel.solve(run.train.task(3), None, learn=False)
    evals, steps = run.channel.evals - e0, run.channel.step_evals - s0
    assert evals > 0 and steps >= evals                     # one macro of 3 steps is one evaluation and three steps


def test_a_longer_ladder_is_a_world_setting_that_leaves_the_default_world_alone():
    from medha.compounding.dsl import TaskGenerator
    d = TaskGenerator(1, grammar="ladder", grammar_seed=1)
    long_ = TaskGenerator(1, grammar="ladder", grammar_seed=1, ladder_len=120)
    assert len(d.lineages[0]) == 96 and len(long_.lineages[0]) == 120
    assert 31_000 in TaskGenerator._LADDER_CACHE and (31_000, 120) in TaskGenerator._LADDER_CACHE   # default keys unchanged
    assert long_.task(120).depth == 120 and d.task(96).depth == 96
    assert lead_config("ladder160-w1-hier-retire", 4).ladder_len == 160
