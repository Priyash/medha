"""Proposal quality for small models: evaluator feedback, tolerant diffs, near-duplicate rejection, lineage notes and the
prompt budget (medha/discovery/prompt.py, evaluate.py, novelty.py and their hooks in loop.py). Every option is off by
default, and off the loop must behave exactly as before."""

import json
import math

import pytest

from medha.discovery import evaluate as fb
from medha.discovery import novelty, prompt as prompts, select
from medha.discovery.evaluate import Evaluator
from medha.discovery.loop import Child, Loop, LoopConfig
from medha.discovery.problems import get
from medha.discovery.propose import Proposal, ScriptedProposer
from medha.discovery.state import Program, RunState

P62, P66 = get("6.2"), get("6.6")

PERTURB = '''
import numpy as np, time

def search(best, budget_s, seed):
    rng = np.random.default_rng(seed)
    a = np.array(best, dtype=float)
    def r(x):
        return 2 * len(x) * np.convolve(x, x).max() / x.sum() ** 2
    cur, t0 = r(a), time.time()
    while time.time() - t0 < budget_s:
        b = np.clip(a + 0.05 * rng.standard_normal(len(a)), 0, None)
        if b.sum() > 0 and r(b) < cur:
            a, cur = b, r(b)
    return a.tolist()
'''


def _cfg(**kw):
    base = dict(islands=1, children_per_island=2, generations=1, budget_s=0.3, smoke_s=0.1, workers=2, seed=3,
                seed_programs=(PERTURB,))
    base.update(kw)
    return LoopConfig(**base)


class Answers:
    """A proposer that replies with fixed raw answers in turn (edits, fences, prose: whatever a model might send)."""

    def __init__(self, texts):
        self.texts, self.n, self.prompts = list(texts), 0, []

    def propose(self, ps):
        out = []
        for p in ps:
            self.prompts.append(p)
            out.append(Proposal(self.texts[self.n % len(self.texts)], "answers", 10, 0.0))
            self.n += 1
        return out


def _edit(old, new, lt="<<<<<<<", eq="=======", gt=">>>>>>>"):
    return f"{lt} SEARCH\n{old}\n{eq}\n{new}\n{gt} REPLACE"


# ------------------------------------------------------------------------------------------------- 2. tolerant diffs
PARENT = ("def search(best, budget_s, seed):\n    step = 0.1\n    for i in range(3):\n        step = step * 0.5\n"
          "        best = best\n    return best\n")


def test_exact_edits_keep_the_exact_path():
    code, paths, why = prompts.apply_edits_tolerant(PARENT, [("    step = 0.1", "    step = 0.2")])
    assert why == "" and paths == ["exact"] and code == prompts.apply_edits(PARENT, [("    step = 0.1", "    step = 0.2")])


def test_indentation_drift_applies_by_whitespace_and_is_reindented():
    old = "for i in range(3):\n    step = step * 0.5"                   # the model dropped one indentation level
    new = "for i in range(5):\n    step = step * 0.7"
    assert prompts.apply_edits(PARENT, [(old, new)]) is None              # the strict path refuses it
    code, paths, why = prompts.apply_edits_tolerant(PARENT, [(old, new)])
    assert why == "" and paths == ["whitespace"]
    assert "    for i in range(5):\n        step = step * 0.7\n" in code and "range(3)" not in code
    compile(code, "x", "exec")


def test_slightly_wrong_context_applies_by_a_unique_fuzzy_match():
    old = "    for i in range(3):\n        step = step*0.50\n        best = best  # keep"
    new = "    for i in range(4):\n        step = step * 0.9\n        best = best"
    code, paths, why = prompts.apply_edits_tolerant(PARENT, [(old, new)])
    assert why == "" and paths == ["fuzzy"] and "range(4)" in code and "0.9" in code and "range(3)" not in code
    compile(code, "x", "exec")


def test_ambiguous_or_unrelated_or_one_line_mismatches_are_never_applied():
    twice = PARENT + "\ndef other(best):\n    for i in range(3):\n        step = step * 0.5\n        best = best\n"
    old = "for i in range(3):\n  step = step * 0.5\n  best = best"
    code, _, why = prompts.apply_edits_tolerant(twice, [(old, "pass")])
    assert code is None and "more than one place" in why
    old = "    for i in range(3):\n        step = step*0.50\n        best = best  # keep"
    code, _, why = prompts.apply_edits_tolerant(twice, [(old, "pass")])  # two fuzzy windows above the threshold
    assert code is None and "more than one place" in why
    code, _, why = prompts.apply_edits_tolerant(PARENT, [("    x = np.zeros(10)\n    y = x + 1", "pass")])
    assert code is None and "matches nowhere" in why
    code, _, why = prompts.apply_edits_tolerant(PARENT, [("    step = 0.3", "    step = 0.2")])   # one line: no fuzzy
    assert code is None and "matches nowhere" in why


def test_loose_markers_are_parsed_and_a_full_program_is_the_fallback():
    text = ("```\n<<<<<< SEARCH  \r\n    step = 0.1\r\n======= \r\n    step = 0.3\r\n>>>>>>>> REPLACE\n```\n"
            "and a deletion:\n<<<<<<< SEARCH\n        best = best\n=======\n>>>>>>> REPLACE")
    assert prompts.extract(text, PARENT)[2] == "no program in the answer"         # the strict parser sees nothing
    code, patch, why, paths = prompts.repair(text, PARENT)
    assert why == "" and patch == "diff" and paths == ["exact", "exact"]
    assert "step = 0.3" in code and "best = best" not in code
    both = _edit("    nothing like this", "    x = 1") + "\n```python\n" + PERTURB + "\n```"
    code, patch, why, _ = prompts.repair(both, PARENT)
    assert patch == "full" and code.strip() == PERTURB.strip()


def test_the_loop_repairs_drifted_edits_only_when_asked_and_counts_the_paths():
    drift = _edit("  rng = np.random.default_rng(seed)\n  a = np.array(best, dtype=float)",    # indentation drift
                  "  rng = np.random.default_rng(seed)\n  a = np.array(best, dtype=float) * 1.0")
    exact = _edit("    cur, t0 = r(a), time.time()", "    cur, t0 = r(a), time.time()  # timed")
    off = Loop(P62, Answers([drift, exact]), _cfg(diff_prob=1.0)).run(log=lambda *_: None)
    kids = [p for p in off.programs if p.patch == "diff"]
    assert sum(p.reason == "diff did not apply" for p in kids) == 1
    assert all("diff_match" not in p.detail for p in off.programs) and "diff_match" not in off.history[-1]
    on = Loop(P62, Answers([drift, exact]), _cfg(diff_prob=1.0, tolerant_diff=True)).run(log=lambda *_: None)
    kids = [p for p in on.programs if p.patch == "diff"]
    assert len(kids) == 2 and all(p.valid for p in kids)
    assert sorted(p.detail["diff_match"] for p in kids) == ["exact", "whitespace"]
    assert on.history[-1]["diff_match"] == {"exact": 1, "whitespace": 1}
    assert "    a = np.array(best, dtype=float) * 1.0\n" in next(p.code for p in kids if p.detail["diff_match"] != "exact")


# ---------------------------------------------------------------------------------------------- 3. novelty rejection
def test_normalised_tokens_ignore_comments_formatting_docstrings_and_constants():
    a = PERTURB
    b = '"""doc"""\n' + PERTURB.replace("0.05", "0.01").replace("    cur, t0", "    # comment\n    cur,   t0")
    assert novelty.tokens(a) == novelty.tokens(b) and novelty.similarity(a, b) == 1.0
    c = PERTURB.replace("            a, cur = b, r(b)", "            a, cur = b, r(b)\n            a = a / a.max()")
    assert 0.9 < novelty.similarity(a, c) < 0.995
    assert novelty.similarity(a, P62.seed_program()) < 0.8
    assert novelty.tokens("def broken(:\n  x = 1  # c") == ["def", "broken", "(", ":", "x", "=", "<num>"]


def test_near_duplicates_are_rejected_before_evaluation_and_siblings_count():
    tweak = PERTURB.replace("0.05", "0.02")                                     # constants only
    new = PERTURB.replace("            a, cur = b, r(b)", "            a, cur = b, r(b)\n            a = a / a.max()")
    prop = ScriptedProposer([tweak, new, new.replace("0.05", "0.07")])
    st = Loop(P62, prop, _cfg(children_per_island=3, novelty=0.995)).run(log=lambda *_: None)
    kids = [p for p in st.programs if p.patch == "full"]
    dup = [p for p in kids if p.reason.startswith(novelty.NEAR_DUPLICATE)]
    assert len(dup) == 2 and all(p.stage == "" and not p.valid for p in dup)    # never evaluated
    assert "of program 0" in dup[0].reason and "a sibling" in dup[1].reason
    assert [p for p in kids if p.valid][0].code.strip() == new.strip()
    assert st.ledger.failures.get("near-duplicate") == 2 and st.history[-1]["near_duplicates"] == 2
    assert novelty.near_duplicate_share(st.programs)["near_duplicates"] == 2


def test_a_fix_of_a_failed_program_is_not_a_duplicate_of_the_failure():
    st = RunState("6.2", 0, 1)
    broken = PERTURB.replace("return a.tolist()", "return None")
    st.programs.append(Program(0, broken, 0, None, 0, reason="not a list"))
    k = Child(0, 0, code=PERTURB)
    assert novelty.NoveltyFilter(0.99).check(st.programs, [k]) == {}


def test_the_post_hoc_share_works_on_a_run_without_the_filter():
    prop = ScriptedProposer([PERTURB.replace("0.05", "0.02"), PERTURB.replace("0.05", "0.03")])
    st = Loop(P62, prop, _cfg()).run(log=lambda *_: None)
    share = novelty.near_duplicate_share(st.programs)
    assert share["children_with_code"] == 2 and share["near_duplicates"] == 2 and share["share"] == 1.0


# ------------------------------------------------------------------------------------------------ 1. evaluator feedback
def test_the_6_2_and_6_6_diagnostics_say_where_the_extremes_are():
    d2 = P62.diagnostics([1.0, 2.0, 2.0, 1.0])
    assert "n=4" in d2 and "max of f*f at t=" in d2 and "lags within 0.1% of the max" in d2 and "Mass by quarter" in d2
    assert len(d2) <= 400
    d6 = P66.diagnostics({"steps_per_unit": 1, "heights": [1.0, 1.0]})
    assert "m=1, n=2 (support 2.000)" in d6 and "R=0.2500000000" in d6 and "t=1 binds" in d6
    assert "Gap to the proved upper bound 0.4107675: 1.608e-01" in d6 and len(d6) <= 400
    from medha.discovery.problems.min_autocorrelation import arcsine_heights, float_ratio

    big = {"steps_per_unit": 1000, "heights": (arcsine_heights(1000, 2.0) * 2)[:3000]}   # n > 2048: the FFT path
    r = float(P66.diagnostics(big).split("R=")[1].split(" ")[0])
    assert r == pytest.approx(float_ratio(big["heights"], 1000), abs=1e-9)


def test_feedback_is_short_and_says_runtime_start_and_failure():
    p = Program(1, "x", 0, 0, 1, fitness=-1.9, value=1.9, stage="full", eval_seconds=12.3,
                detail={"diagnostics": "n=600, R=1.9.", "start_value": 1.9, "full_seconds": 9.9})
    text = fb.feedback(P62, p, budget_s=10, smoke_s=2)
    assert "n=600" in text and "exactly its starting score" in text and "9.9 s of its 10 s budget" in text
    bad = Program(2, "x", 0, 0, 1, reason="timed out", stage="smoke", eval_seconds=2.5, detail={"steps": 3})
    text = fb.feedback(P62, bad, budget_s=10, smoke_s=2)
    assert "Failure: timed out" in text and "steps=3" in text and "last stage reached: smoke" in text
    long = Program(3, "x", 0, 0, 1, reason="E" * 2000, detail={"diagnostics": "D" * 400, "note": "N" * 300})
    assert len(fb.feedback(P62, long, budget_s=10, smoke_s=2)) <= fb.FEEDBACK_CHARS


def test_a_failed_full_run_is_noted_by_the_evaluator():
    code = PERTURB.replace("    rng = ", "    if budget_s > 0.2:\n        raise RuntimeError('boom')\n    rng = ")
    ev = Evaluator(P62, budget_s=0.3, smoke_s=0.1)(code, P62.baseline(), 1)
    assert ev.stage == "smoke" and ev.score.valid and "the full run failed (RuntimeError: boom" in ev.note


def test_the_loop_shows_the_parents_feedback_in_the_next_prompt():
    prop = Answers(["```python\n" + PERTURB.replace("0.05", "0.04") + "\n```"])
    lp = Loop(P62, prop, _cfg(generations=2, feedback=True))
    st = lp.run(log=lambda *_: None)
    seed = st.programs[0]
    assert "diagnostics" in seed.detail and "start_value" in seed.detail and seed.detail["full_seconds"] > 0
    assert all("What the evaluator saw when it ran this program:" in p for p in prop.prompts)
    assert any("max of f*f at t=" in p and "Runtime:" in p for p in prop.prompts)
    assert all("prompt_tokens" in p.detail for p in st.programs if p.patch == "full")


# ---------------------------------------------------------------------------------------------------- 4. meta-notes
def test_lineage_notes_say_which_edit_kinds_and_ideas_paid_off():
    st = RunState("6.2", 0, 1)
    base = PERTURB
    grow = PERTURB.replace("    return a.tolist()", "    a = np.repeat(a, 2)\n    return a.tolist()")
    anneal = PERTURB.replace("        if b.sum()", "        temperature = 0.1\n        if b.sum()")
    st.programs = [Program(0, base, 0, None, 0, fitness=-1.6, value=1.6, patch="seed"),
                   Program(1, grow, 0, 0, 1, fitness=-1.55, value=1.55, patch="diff", detail={"asked_diff": True}),
                   Program(2, anneal, 0, 0, 1, fitness=-1.7, value=1.7, patch="full", detail={"asked_diff": True}),
                   Program(3, base.replace("0.05", "0.5"), 0, 0, 1, fitness=-1.65, value=1.65, patch="full"),
                   Program(4, "x", 0, 0, 1, reason="timed out", patch="full"),
                   Program(5, "y", 0, 0, 1, reason="timed out", patch="full")]
    notes = fb.lineage_notes(st)
    text = " ".join(notes)
    assert notes[0].startswith("5 proposals so far: 3 valid, 1 beat their parent (diff edits 1/1, full rewrites 0/4)")
    assert "1 edit requests came back as full programs" in notes[0]
    assert "continuation in resolution" in text and "annealing" in text and "constants only" in text
    assert "timed out (2)" in text and "run out of time" in text and sum(map(len, notes)) <= 600


def test_the_loop_writes_lineage_notes_and_the_next_prompts_show_them():
    prop = Answers(["```python\n" + PERTURB.replace("0.05", "0.04").replace("    cur,", "    lr = 1\n    cur,") + "\n```",
                    "```python\n" + PERTURB.replace("    cur,", "    kick = 2\n    cur,") + "\n```"])
    st = Loop(P62, prop, _cfg(generations=2, meta_every=1)).run(log=lambda *_: None)
    assert st.history[0]["meta"][0].startswith("2 proposals so far")
    assert "What has worked in this run so far" not in prop.prompts[0]
    assert all("What has worked in this run so far" in p for p in prop.prompts[2:])


# --------------------------------------------------------------------------------------------------- 5. prompt economy
def test_the_prompt_budget_cuts_inspirations_first_and_keeps_the_parent_lines():
    seed = P66.seed_program()
    par = Program(0, seed, 0, None, 0, fitness=0.41, value=0.41)
    near = Program(1, seed.replace("BETA_LAST = 1e7", "BETA_LAST = 1e8"), 0, None, 0, fitness=0.4, value=0.4)
    far = Program(2, P62.seed_program(), 0, None, 0, fitness=0.3, value=0.3)
    kw = dict(best_value=0.41, hints=True, budget_s=30, diff=True)
    full = prompts.build(P66, par, [near, far], **kw)
    assert prompts.estimate_tokens(full) > 4000                                # the 6.6 prompt did not fit before
    roomy = prompts.build(P66, par, [near, far], max_prompt_tokens=20000, **kw)
    assert "```diff" in roomy and "+BETA_LAST = 100000000.0" in roomy            # a near relative is shown as a diff
    tight = prompts.build(P66, par, [near, far], feedback="F" * 600, meta=["M" * 150] * 3, max_prompt_tokens=3800, **kw)
    assert prompts.estimate_tokens(tight) <= 3800 and "F" * 600 in tight and "M" * 150 in tight
    assert "Earlier programs" not in tight                                     # the inspirations went first
    body = prompts.strip_module_docstring(seed)
    assert body in tight and len(body) < len(seed)                             # the parent's lines, verbatim
    mid = prompts.build(P62, Program(0, P62.seed_program(), 0, None, 0, fitness=-1.6, value=1.6), [far],
                        max_prompt_tokens=3500, **kw)
    assert "Earlier programs" in mid and P62.seed_program().strip() in mid     # a short parent keeps its docstring


def test_prompt_options_left_at_their_defaults_change_nothing():
    par = Program(0, PERTURB, 0, None, 0, fitness=-1.6, value=1.6, reason="slow")
    ins = [Program(1, P62.seed_program(), 0, None, 0, fitness=-1.7, value=1.7)]
    a = prompts.build(P62, par, ins, best_value=1.6, scratchpad=["n"], hints=True, budget_s=3, diff=True)
    b = prompts.build(P62, par, ins, best_value=1.6, scratchpad=["n"], hints=True, budget_s=3, diff=True, feedback="",
                      meta=(), max_prompt_tokens=0)
    assert a == b and "its last evaluation said: slow" in a and "What the evaluator saw" not in a


def test_with_every_option_off_the_run_is_unchanged():
    cfg = _cfg(generations=2, diff_prob=0.5)
    assert not cfg.quality
    a = Loop(P62, ScriptedProposer([PERTURB.replace("0.05", s) for s in ("0.02", "0.03", "0.04")]), cfg)
    st = a.run(log=lambda *_: None)
    assert all(set(p.detail) <= {"steps", "support"} for p in st.programs)
    assert all(set(h) == {"generation", "best", "llm_calls", "tokens", "eval_seconds", "valid_children"}
               for h in st.history)
    with pytest.raises(ValueError):
        LoopConfig(novelty=1.5)
    with pytest.raises(ValueError):
        LoopConfig(meta_every=-1)


# --------------------------------------------------------------------------------------------------- the script
def test_the_script_takes_the_proposal_quality_flags_and_reports_the_ab_metrics(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    cmd = [sys.executable, str(root / "scripts/run/run_discovery.py"), "--problem", "6.2", "--scripted", "--generations",
           "2", "--islands", "1", "--children", "3", "--budget-s", "0.3", "--smoke-s", "0.1", "--driver", "plain",
           "--proposal-quality", "--out", str(tmp_path)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
    rep = json.loads((tmp_path / "report.json").read_text())
    cfg = rep["config"]
    assert cfg["feedback"] and cfg["tolerant_diff"] and cfg["novelty"] == 0.995 and cfg["meta_every"] == 2
    assert cfg["max_prompt_tokens"] == 3800
    q = rep["proposal_quality"]
    assert q["llm_calls"] == 6 and q["proposals"] == 6 and 0 <= q["valid_share"] <= 1
    assert q["prompt_tokens"]["max"] <= 3800 and set(q["near_duplicates"]) >= {"share", "near_duplicates"}
    assert math.isfinite(q["gain_per_proposal"]) and "meta" in rep["history"][1]
    bad = subprocess.run(cmd[:-3] + ["--seed-program", "problem", "--mutation-control", "--novelty", "0.99", "--out",
                                     str(tmp_path / "x")], capture_output=True, text=True, timeout=60, check=False)
    assert bad.returncode != 0 and "--novelty" in bad.stderr


def test_the_substantive_instruction_is_added_only_when_asked_and_keeps_the_default_prompt_unchanged():
    from medha.discovery import prompt as prompts
    from medha.discovery.problems import get
    from medha.discovery.state import Program

    for key in ("6.6", "6.60p12"):
        p = get(key)
        par = Program(0, p.seed_program(), 0, None, 0, value=0.4)
        plain = prompts.build(p, par, [], best_value=0.4)
        asked = prompts.build(p, par, [], best_value=0.4, substantive=True)
        assert prompts.SUBSTANTIVE not in plain and prompts.SUBSTANTIVE in asked and "IDEA:" in asked
        assert asked.replace(prompts.SUBSTANTIVE + "\n\n", "") == plain


def test_a_run_stops_loudly_when_the_model_keeps_failing():
    import pytest

    from medha.discovery.loop import Loop, LoopConfig, ModelUnavailable
    from medha.discovery.problems import get
    from medha.gateway.client import FAILED, Proposal

    class Dead:
        def propose(self, prompts):
            return [Proposal(f"{FAILED}: generation thread died)", "dead", 0, 0.0) for _ in prompts]

    cfg = LoopConfig(islands=1, children_per_island=2, generations=50, budget_s=0.2, smoke_s=0.1, workers=1,
                     max_failed_streak=5)
    with pytest.raises(ModelUnavailable):
        Loop(get("6.2"), Dead(), cfg).run(log=lambda *a: None)


def test_local_servers_get_one_request_at_a_time():
    from medha.gateway.client import client_for
    from medha.gateway.registry import Endpoint

    ep = Endpoint("fast", "m", "http://127.0.0.1:8080/v1", concurrency=1)
    client, _ = client_for(ep, 0.8)
    assert getattr(client, "max_concurrency", getattr(client, "concurrency", None)) == 1


# ------------------------------------------------------------------------------------- copies and what was tried
def test_an_unchanged_copy_of_the_parent_is_named_as_such_only_with_proposal_quality_on():
    from medha.discovery.loop import UNCHANGED

    copy = "IDEA: keep everything as it is\n```python\n" + PERTURB + "\n```"
    st = Loop(P62, Answers([copy]), _cfg(substantive=True)).run(log=lambda *_: None)
    kids = [p for p in st.programs if p.patch == "full"]
    assert kids and all(p.reason == UNCHANGED and p.eval_seconds == 0 for p in kids)
    assert all(p.detail["idea"] == "keep everything as it is" for p in kids)
    assert st.ledger.failures == {UNCHANGED: len(kids)}
    st = Loop(P62, Answers([copy]), _cfg()).run(log=lambda *_: None)          # every option off: as before
    kids = [p for p in st.programs if p.patch == "full"]
    assert all(p.reason == "repeat of an earlier program" and "idea" not in p.detail for p in kids)


def test_the_idea_line_is_read_from_the_answer():
    assert prompts.idea_line("IDEA: anneal the acceptance\n```python\nx\n```") == "anneal the acceptance"
    assert prompts.idea_line("Sure.\n**IDEA: use   block_gain**\n") == "use block_gain"
    assert prompts.idea_line("no idea here") == ""
    assert len(prompts.idea_line("IDEA: " + "x" * 500)) == prompts.MAX_IDEA_CHARS


def test_tried_lines_say_what_each_recent_child_tried_and_how_it_fared():
    from medha.discovery.loop import UNCHANGED, tried_lines

    st = RunState("6.2", 0, 1)
    st.programs = [Program(0, "a", 0, None, 0, fitness=-1.6, value=1.6, patch="seed"),
                   Program(1, "b", 0, 0, 1, fitness=-1.5, value=1.5, patch="diff", detail={"idea": "restarts"}),
                   Program(2, "a", 0, 0, 1, reason=UNCHANGED, patch="diff", detail={"idea": "tabu"}),
                   Program(3, "c", 0, 0, 1, fitness=-1.7, value=1.7, patch="full"),
                   Program(4, "d", 0, 0, 1, reason="repeat of an earlier program", patch="full"),
                   Program(5, "e", 0, 0, 1, reason="near-duplicate: of program 1 (similarity 0.999)", patch="diff"),
                   Program(6, "f", 0, 0, 1, reason="AttributeError: 'State' object has no attribute 'temp'", patch="full"),
                   Program(7, "g", 0, 1, 2, fitness=-1.4, value=1.4, patch="full", detail={"idea": "swap pairs"})]
    lines = tried_lines(st, st.programs[0])
    assert len(lines) == 6                                  # the parent's last 5 children + 1 idea from elsewhere
    text = "\n".join(lines)
    assert "restarts" not in text                           # older than the parent's last five
    assert "from this program: tabu -> rejected: an unchanged copy of its parent" in text
    assert "(no IDEA line; a full rewrite) -> valid, did not beat its parent (-1.7 vs -1.6)" in text
    assert "rejected: a repeat of an earlier program" in text and "rejected: a near-copy" in text
    assert "failed: AttributeError: 'State' object has no attribute 'temp'" in text
    assert lines[-1] == "from another program: swap pairs -> valid, beat its parent (-1.4 vs -1.5)"
    assert tried_lines(st, st.programs[0], noise=0.5)[-1].endswith("did not beat its parent (-1.4 vs -1.5)")
    assert tried_lines(RunState("6.2", 0, 1, programs=st.programs[:1]), st.programs[0]) == []


def test_the_next_prompt_lists_what_was_tried_and_says_copies_are_rejected():
    copy = "IDEA: change nothing\n```python\n" + PERTURB + "\n```"
    prop = Answers([copy])
    Loop(P62, prop, _cfg(generations=2, substantive=True)).run(log=lambda *_: None)
    assert prompts.TRIED_HEADER not in prop.prompts[0]      # nothing tried yet: the first prompt is as before
    later = prop.prompts[2:]
    assert later and all(prompts.TRIED_HEADER in p and "change nothing -> rejected: an unchanged copy of its parent" in p
                         for p in later)
    par = Program(0, PERTURB, 0, None, 0, fitness=-1.6, value=1.6)
    assert prompts.build(P62, par, [], best_value=1.6) == prompts.build(P62, par, [], best_value=1.6, tried=())


# ------------------------------------------------------------------------------------- small-model options
P660 = get("6.60p12")
SEED660 = P660.seed_program()
SEED_VIEW = P660.program_view(SEED660)
NEW_ACCEPT = ("IDEA: anneal\n```python\nT0 = 2.0\n\nSTUCK = 5\n\ndef temperature(state):\n"
              "    return T0 * max(0.05, state.time_left() / (state.time_left() + state.elapsed() + 1e-9))\n\n"
              "def accept(move, delta, state, rng):\n"
              "    return delta <= 0 or rng.random() < np.exp(-delta / temperature(state))\n```\nDone.")


def _small_loop(proposer=None, **kw):
    base = dict(islands=2, children_per_island=2, seed_programs=(SEED660,), selection="puct", seed=1)
    base.update(kw)
    return Loop(P660, proposer, LoopConfig(**base), evaluator=object())


def _state660(extra=()):
    st = RunState(P660.key, 1, 2, best_construction=[])
    st.best_value = 31.0
    st.programs = [Program(i, SEED660, i, None, 0, fitness=31.0, value=31.0, patch="seed") for i in range(2)]
    for code, detail in extra:
        st.programs.append(Program(len(st.programs), code, 0, 0, 0, fitness=31.5, value=31.5, patch="diff",
                                   detail=detail))
    return st


def test_small_model_options_left_off_keep_every_prompt_byte_identical():
    assert not LoopConfig().small
    for p, code in ((P62, PERTURB), (P660, SEED660)):
        par = Program(0, code, 0, None, 0, fitness=1.0, value=1.0)
        ins = [Program(1, code.replace("0.05", "0.07").replace("STUCK = 800", "STUCK = 700"), 0, 0, 0, value=1.1)]
        for kw in ({}, {"max_prompt_tokens": 3800, "substantive": True}):
            a = prompts.build(p, par, ins, best_value=1.0, **kw)
            b = prompts.build(p, par, ins, best_value=1.0, inspiration_summaries=None, direction="", nonce="", hook="",
                              hook_signature="", helpers=False, guidance=(), **kw)
            assert a == b and "Request " not in a and "Safe helpers" not in a and "Direction for" not in a
    # the loop with every small-model option off builds exactly the prompt prompts.build gives without them
    lp = _small_loop()
    st = _state660()
    st = _state660([(SEED660.replace("STUCK = 800", "STUCK = 700"), {})])
    insp = select.inspirations(st, 0, 0, 2)
    assert insp                                                                      # the comparison shows code
    kid = lp.node_prompt(st, [Child(0, 0)])[0]
    assert kid.prompt == prompts.build(P660, st.programs[0], insp, best_value=31.0, budget_s=10.0)
    assert kid.info == {}


def test_summary_mode_shows_inspirations_as_ideas_with_grades_and_never_their_code():
    wander = SEED_VIEW.replace("def init(", "def wander(state, rng):\n    return random_point(state, rng)\n\n\n"
                                           "def init(").replace("STUCK = 800", "STUCK = 333")
    st = _state660([(P660.compose(wander), {"idea": "a wandering helper"})])
    on = _small_loop(inspiration_mode="summary", inspirations=2)
    off = _small_loop(inspirations=2)
    insp = [st.programs[2], st.programs[1]]
    text = prompts.build(P660, st.programs[0], insp, best_value=31.5,
                         inspiration_summaries=[on.inspiration_summary(st, q) for q in insp])
    plain = prompts.build(P660, st.programs[0], insp, best_value=31.5)
    assert "def wander" in plain and "STUCK = 333" in plain                         # code mode: the code is shown
    assert "def wander" not in text and "STUCK = 333" not in text and "random_point" not in text
    assert prompts.SUMMARY_HEADER in text and "Earlier programs and their scores" not in text
    line = on.inspiration_summary(st, st.programs[2])
    assert line.startswith("score 31.5 (its parent 31): added wander; STUCK 800 -> 333") and "a wandering helper" in line
    assert on.inspiration_summary(st, st.programs[1]).endswith("a seed program of this run")
    kid = on.node_prompt(st, [Child(0, 0)])[0]                                      # through the loop as well
    assert "def wander" not in kid.prompt and prompts.SUMMARY_HEADER in kid.prompt
    assert st.programs[2] in select.inspirations(st, 0, 0, 2)
    assert "def wander" in off.node_prompt(st, [Child(0, 0)])[0].prompt
    graded = _small_loop(inspiration_mode="summary", fitness="graded")
    assert graded.inspiration_summary(st, st.programs[2]).startswith("grade 31.5")
    assert prompts.describe_change(SEED_VIEW, SEED_VIEW + "# a comment\n").startswith("the same code")
    assert prompts.describe_change("x = (", SEED_VIEW).startswith("a rewrite")
    with pytest.raises(ValueError):
        LoopConfig(inspiration_mode="pictures")


def test_directions_differ_per_child_cycle_across_generations_and_make_equal_prompts_differ():
    st = _state660()
    lp = _small_loop(directions=True)
    kids = lp.node_prompt(st, [Child(0, 0, group=g) for g in range(4)])
    names = [k.info["direction"] for k in kids]
    assert len(set(names)) == 4 and len({k.info["nonce"] for k in kids}) == 4
    assert all(f"change the {n}" in k.prompt and k.info["nonce"] in k.prompt for n, k in zip(names, kids))
    assert len({k.prompt for k in kids}) == 4                                        # one parent, four prompts
    dirs = [d[0] for d in P660.search_directions]
    assert names == dirs[:4]
    st.generation = 1                                                                # the cycle continues
    assert [k.info["direction"] for k in lp.node_prompt(st, [Child(0, 0, group=g) for g in range(4)])] == dirs[4:8]
    again = _small_loop(directions=True).node_prompt(st, [Child(0, 0, group=g) for g in range(4)])
    assert [k.prompt for k in again] == [k.prompt for k in lp.node_prompt(st, [Child(0, 0, group=g) for g in range(4)])]
    # a problem without its own list cycles the generic one
    gen = Loop(P62, None, _cfg(children_per_island=3, directions=True), evaluator=object())
    st62 = RunState("6.2", 0, 1, programs=[Program(0, PERTURB, 0, None, 0, fitness=-1.6, value=1.6, patch="seed")])
    st62.best_value = 1.6
    got = [k.info["direction"] for k in gen.node_prompt(st62, [Child(0, 0, group=g) for g in range(3)])]
    assert got == [d[0] for d in prompts.DIRECTIONS[:3]]


def test_hook_splice_replaces_only_the_named_function_and_keeps_every_other_line():
    body = prompts.hook_code(NEW_ACCEPT, "accept")
    new, why, info = prompts.splice_function(SEED_VIEW, body, "accept", P660.editable_hooks(SEED660)["accept"])
    assert why == "" and new is not None
    assert info["hook_added"] == ["T0", "temperature"] and info["hook_ignored"] == ["STUCK"]
    assert "STUCK = 800" in new and "STUCK = 5" not in new                          # other names are never rebound
    old_lines = SEED_VIEW.split("\n")
    cut = old_lines.index("def accept(move, delta, state, rng):")
    assert new.split("\n")[:cut] == old_lines[:cut]                                 # everything before: verbatim
    assert "np.exp(-delta / temperature(state))" in new and "return True" not in new
    program = P660.program_from_view(new)
    assert P660.check_program(program) is None
    # a function the parent lacks is added; a helper of the policy (grow) is a hook too
    no_init = P660.compose(SEED_VIEW.replace("def init(state, rng):\n    state.memory.update(tabu=np.zeros("
                                             "state.ncell, dtype=np.int64), kick=state.step)\n", ""))
    assert "init" in P660.editable_hooks(no_init) and "grow" in P660.editable_hooks(SEED660)
    assert P660.hook_for("grow", SEED660) == "grow"
    assert P660.hook_for("grow", P660.compose(SEED_VIEW.replace("grow(", "expand("))) == "propose_move"
    # unfenced answers are found too
    assert prompts.hook_code("def accept(move, delta, state, rng):\n    return delta < 1\nThat is all.", "accept") == \
        "def accept(move, delta, state, rng):\n    return delta < 1\n"


@pytest.mark.parametrize("answer, why", [
    ("```python\ndef propose_move(state, rng):\n    return None\n```", "no definition of accept()"),
    ("```python\ndef accept(move, delta, state, rng):\n    return (delta <\n```", "SyntaxError in the answer"),
    ("```python\ndef accept(move, delta):\n    return delta <= 0\n```", "must keep its parameters"),
    ("```python\ndef accept(move, delta, state, rng):\n    return delta <= 0 or state.temp > 1\n```",
     "reads state.temp"),                                                              # check_program after the splice
    ("```python\ndef accept(move, delta, state, rng):\n    score = delta + state.block_gain(move[1])\n"
     "    return delta <= 0\n```", "computes score but never uses it"),             # the sanity check's dead edit
])
def test_a_bad_hook_answer_is_rejected_before_evaluation(answer, why):
    lp = _small_loop(Answers([answer]), hook_mode=True)
    st = _state660()
    kid = Child(0, 0)
    kid.info = {"hook": "accept"}
    lp.node_propose(st, [kid])
    lp.node_check(st, [kid])
    assert kid.reason and why in kid.reason, kid.reason


def test_hook_mode_through_the_loop_asks_for_one_function_and_splices_the_answer():
    prop = Answers([NEW_ACCEPT])
    lp = _small_loop(prop, hook_mode=True, directions=True)
    st = _state660()
    kids = lp.node_propose(st, lp.node_prompt(st, [Child(0, 0, group=0)]))           # direction 0: the acceptance rule
    lp.node_check(st, kids)
    k = kids[0]
    assert k.info["hook"] == "accept" and "Rewrite only the function `accept(move, delta, state, rng)" in prop.prompts[0]
    assert "Reply with the complete policy" not in prop.prompts[0] and not k.diff
    assert k.reason == "" and k.patch == "diff" and P660.check_program(k.code) is None
    assert P660.program_view(k.code).count("def ") == SEED_VIEW.count("def ") + 1  # + the new helper only
    with pytest.raises(ValueError):
        Loop(P62, None, _cfg(hook_mode=True), evaluator=object())                    # needs editable hooks


def test_helpers_and_guidance_are_in_the_prompt_only_when_asked():
    par = Program(0, SEED660, 0, None, 0, fitness=31.0, value=31.0)
    plain = prompts.build(P660, par, [], best_value=31.0)
    both = prompts.build(P660, par, [], best_value=31.0, helpers=True, guidance=P660.worked_guidance)
    assert "Safe helpers" in both and "random_free_cell(state, rng" in both and prompts.GUIDANCE_HEADER in both
    assert "```" not in "\n".join(P660.worked_guidance) and len(P660.worked_guidance) in (2, 3)
    assert all(g.split(":")[0] in both for g in P660.worked_guidance)
    assert "Safe helpers" not in plain and prompts.GUIDANCE_HEADER not in plain


def test_the_small_model_preset_turns_every_option_on(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    cmd = [sys.executable, str(root / "scripts/run/run_discovery.py"), "--problem", "6.60p12", "--seed-program",
           "problem", "--scripted", "--generations", "1", "--islands", "1", "--children", "2", "--budget-s", "0.4",
           "--smoke-s", "0.2", "--workers", "1", "--driver", "plain", "--small-model", "--out", str(tmp_path)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
    rep = json.loads((tmp_path / "report.json").read_text())
    cfg = rep["config"]
    assert cfg["inspiration_mode"] == "summary" and cfg["directions"] and cfg["hook_mode"] and cfg["helpers"]
    assert cfg["guidance"]
    st = RunState.load(tmp_path / "state.json")
    kids = [p for p in st.programs if p.patch in ("full", "diff")]
    assert len(kids) == 2 and all("hook" in p.detail and "direction" in p.detail for p in kids)
    bad = subprocess.run(cmd[:-2] + ["--control", "--out", str(tmp_path / "c")], capture_output=True, text=True,
                         timeout=60, check=False)
    assert bad.returncode != 0 and "--hook-mode" in bad.stderr
