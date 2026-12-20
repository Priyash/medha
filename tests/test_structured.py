"""Structured-family mode (medha/discovery/structured.py, problems/*_family.py): the frame, the refusals, the objective
parts' exact gradients and projections, the fixed engine, scoring, graded hooks, and the loop on a tiny instance."""

from __future__ import annotations

import math

import numpy as np
import pytest

from medha.discovery import prompt as prompts
from medha.discovery.evaluate import Evaluator
from medha.discovery.grading import Benchmark, supports_grading
from medha.discovery.loop import Loop, LoopConfig
from medha.discovery.problems import get
from medha.discovery.problems import erdos_overlap_family as e65
from medha.discovery.problems import signed_autocorrelation_family as s64
from medha.discovery.problems.erdos_overlap import admissible
from medha.discovery.propose import ScriptedProposer
from medha.discovery.state import Program
from medha.discovery.structured import END, START, StructuredFamily, block_lines

SMALL = {"6.4bs": lambda: s64.SignedAutocorrelationFamily64b(n=80, evals=3000),
         "6.5s": lambda: e65.ErdosOverlapFamily65(n=80, evals=3000)}


def run_inline(p: StructuredFamily, block: str, seed: int = 1, opts: dict | None = None):
    ns = {"__name__": "candidate"}
    exec(compile(p.compose(block), "<c>", "exec"), ns)
    return ns["search"](opts or {}, 30.0, seed)


def test_registered_with_seeds_that_pass_the_frame_check():
    for key, cls in (("6.4bs", s64.SignedAutocorrelationFamily64b), ("6.5s", e65.ErdosOverlapFamily65),
                     ("6.4bh", s64.SignedAutocorrelationHybrid64b), ("6.5h", e65.ErdosOverlapHybrid65)):
        p = get(key)
        assert isinstance(p, cls) and p.direction == "min" and supports_grading(p)
        for variant in p.seed_families:
            code = p.seed_program(variant)
            assert p.check_program(code) is None, (key, variant)
            assert p.program_from_view(p.program_view(code)) == code
            assert START not in p.program_view(code) and "def search(" not in p.program_view(code)
        assert block_lines(p.seed_program()) <= 20                       # the seed is deliberately simple


@pytest.mark.parametrize("edit, why", [
    (lambda c: c.replace("BETAS = (1e2,", "BETAS = (1e3,"), "fixed part differs"),
    (lambda c: c.replace("def init_params(rng):", "def init_param(rng):"), "no top-level init_params"),
    (lambda c: c.replace("    u = unit(n)\n", "    u = unit(n)\n    q = objective(u)\n", 1), "fixed part's objective"),
    (lambda c: c.replace("    u = unit(n)\n", "    u = unit(n)\n    q = u.__class__\n", 1), "private attribute"),
    (lambda c: c.replace("def family(", "import os\n\n\ndef family(", 1), "import only numpy"),
    (lambda c: c.replace("    u = unit(n)\n", "    u = magic(n)\n", 1), "never defines"),
    (lambda c: c.replace(END, "def edge(u, a):\n    return u\n" + END), "redefines the fixed part's edge"),
    (lambda c: c.replace(END, "\n".join(f"x{i} = {i}" for i in range(90)) + "\n" + END), "longer than 80 lines"),
    (lambda c: c.replace(END, "T = [" + ", ".join(["0.123456789"] * 600) + "]\n" + END), "characters"),
    (lambda c: c + "print(1)\n", "after the family block"),
])
def test_tampering_and_inadmissible_blocks_are_refused(edit, why):
    p = get("6.4bs")
    reason = p.check_program(edit(p.seed_program()))
    assert reason and why in reason, reason


def test_helpers_may_be_shadowed_by_locals_and_numpy_math_imports_are_allowed():
    p = get("6.5s")
    block = ("import math\nimport numpy as np\n\n\ndef family(params, n):\n    grid = unit(n)\n    "
             "return cos_series(grid, params) + math.pi * 0\n\n\ndef init_params(rng):\n    return [1.0, 0.5]\n")
    assert p.check_program(p.compose(block)) is None


@pytest.mark.parametrize("mod", [s64, e65])
def test_the_smoothed_objective_has_the_exact_gradient_and_tends_to_the_score(mod):
    ns: dict = {}
    exec("import math\nimport numpy as np\n" + mod.OBJECTIVE, ns)
    rng = np.random.default_rng(3)
    h = ns["project"](rng.random(40) + 0.3)
    for beta in (5.0, 300.0):
        f, g = ns["smooth"](h, beta)
        num = np.array([(ns["smooth"](h + 1e-6 * e, beta)[0] - ns["smooth"](h - 1e-6 * e, beta)[0]) / 2e-6
                        for e in np.eye(40)])
        assert np.abs(num - g).max() <= 1e-5 * np.abs(g).max()
    v = ns["objective"](h)
    f_sharp, _ = ns["smooth"](h, 1e7)
    assert v - 1e-12 <= f_sharp <= v + 1e-6


def test_the_erdos_projection_has_mean_one_half_in_bounds_and_finalize_is_exactly_admissible():
    ns: dict = {}
    exec("import math\nimport numpy as np\n" + e65.OBJECTIVE, ns)
    rng = np.random.default_rng(0)
    for v in (rng.standard_normal(101) * 3, np.full(50, 7.0), np.linspace(-5, 5, 64)):
        h = ns["project"](v)
        assert abs(h.mean() - 0.5) < 1e-12 and h.min() >= 0 and h.max() <= 1
        p = ns["finalize"](h)
        assert admissible(p) and abs(get("6.5").evaluate(p).value - ns["objective"](h)) < 1e-9


@pytest.mark.parametrize("key", ["6.4bs", "6.5s"])
def test_the_engine_fits_the_seed_deterministically_and_the_score_is_the_base_scorer(key):
    p = SMALL[key]()
    a = run_inline(p, p.seed_family(), seed=5)
    b = run_inline(p, p.seed_family(), seed=5)
    assert a["construction"] == b["construction"] and a["stats"]["evals"] == b["stats"]["evals"]
    st = a["stats"]
    assert st["n"] == 80 and st["evals"] <= 3000 + 200 and st["starts"] >= 1 and not st["time_capped"]
    s = p.evaluate(a)
    assert s.valid and s.value == p.base.evaluate(a["construction"]).value
    assert abs(s.value - st["value"]) < 1e-9                              # the engine's own value is the base score
    assert s.value < p.worst_value and s.detail["n_params"] == len(a["params"])
    assert abs(float(p.certify(a)) - s.value) < 1e-9
    assert "parameters" in p.diagnostics(a) and "fitted params" in p.diagnostics(a)


def test_a_family_reading_more_parameters_than_init_params_gives_gets_them_added_at_zero():
    p = SMALL["6.4bs"]()
    block = ("def family(params, n):\n    u = unit(n)\n    return params[0] * u ** -0.4 + params[1] + params[4] * u\n\n\n"
             "def init_params(rng):\n    return [1.0, 0.3]\n")
    out = run_inline(p, block)
    assert out["stats"]["params_added"] == 3 and out["stats"]["n_params"] == 5 and p.evaluate(out).valid


@pytest.mark.parametrize("names, init, added", [("a, alpha, b, c, d, e, f", "[1.0, 0.4, 0.3, 0.0, 0.0]", 2),
                                                 ("a, alpha, b", "[1.0, 0.4, 0.3, 0.1, 0.1]", -2)])
def test_a_family_unpacking_a_different_number_of_parameters_gets_exactly_that_many(names, init, added):
    # the 19 Dec pilot lost 2 of 4 hook-mode children to "not enough values to unpack (expected 6, got 5)"
    p = SMALL["6.4bs"]()
    block = (f"def family(params, n):\n    u = unit(n)\n    {names} = params\n    return a * u ** (-alpha) + b\n\n\n"
             f"def init_params(rng):\n    return {init}\n")
    out = run_inline(p, block)
    assert out["stats"]["params_added"] == added and out["stats"]["n_params"] == len(names.split(","))
    assert p.evaluate(out).valid and "against init_params" in p.diagnostics(out)


def test_a_family_that_fails_at_its_start_reports_why():
    p = SMALL["6.5s"]()
    with pytest.raises(Exception, match="family\\(params, n\\) must return n = 80 heights"):
        run_inline(p, "def family(params, n):\n    return np.ones(n + 1)\n\n\ndef init_params(rng):\n    return [1.0]\n")
    with pytest.raises(Exception, match="family\\(params, n\\) raised ZeroDivisionError"):
        run_inline(p, "def family(params, n):\n    return 1 / 0\n\n\ndef init_params(rng):\n    return [1.0]\n")


def test_the_options_start_sets_n_and_the_budget_and_the_sandbox_runs_the_program():
    p = SMALL["6.4bs"]()
    ev = Evaluator(p, budget_s=20.0, smoke_s=5.0)(p.seed_program(), {"n": 60, "evals": 1500}, 2)
    assert ev.score.valid and ev.stage == "full" and len(ev.construction["construction"]) == 60
    assert ev.construction["stats"]["eval_budget"] == 1500


def test_graded_hooks_cases_grade_and_worst_value():
    p = SMALL["6.5s"]()
    bench = Benchmark(p)
    assert len(bench.cases) == p.CASES and len({c.seed for c in bench.cases}) == p.CASES
    assert all(c.start == {"n": 80, "evals": 3000} and c.instance is None for c in bench.cases)
    rows = [{"valid": True, "value": 0.40}, {"valid": True, "value": 0.38}, {"valid": False, "value": math.nan}]
    assert bench.grade(rows) == pytest.approx(-(0.40 + 0.38 + 0.5) / 3)
    assert get("6.4bs").grade_noise > 0 and get("6.5s").grade_noise > 0
    assert p.promote_start(None)["evals"] > p.evals


def test_hooks_directions_and_the_prompt_describe_the_family_api():
    p = get("6.4bs")
    code = p.seed_program("rich")
    hooks = p.editable_hooks(code)
    assert {"family", "init_params", "describe"} <= set(hooks)
    assert p.hook_for("grow", code) == "family" and p.hook_for("init_params", code) == "init_params"
    assert all(p.hook_for(h, code) in hooks for _, h, _ in p.search_directions)
    parent = Program(0, p.seed_program(), 0, None, 0, fitness=-1.57, value=1.57)
    text = prompts.build(p, parent, [], best_value=1.57, substantive=True, tried=["x"], max_prompt_tokens=3800)
    assert "def family(params, n)" in text and "EVOLVE-BLOCK" not in text and "def search(" not in text
    assert "200000 family calls" in text and "pw_linear" in text and "1.4557" in text
    assert "discarded without being run" not in text and "IDEA:" in text
    hooked = prompts.build(p, parent, [], best_value=1.57, hook="family", hook_signature=hooks["family"])
    assert "of the family above" in hooked and "policy" not in hooked
    view = p.program_view(p.seed_program())
    new, why, _ = prompts.splice_function(view, "def init_params(rng):\n    return [1.0, 0.5, 0.2, 0.0, 0.0]\n",
                                          "init_params", hooks["init_params"])
    assert why == "" and p.check_program(p.program_from_view(new)) is None


def test_save_if_record_writes_only_a_certified_record(tmp_path):
    p = get("6.4bs")
    assert p.save_if_record({"construction": [1.0] * 10}, root=tmp_path) is None          # scores 2: no record
    p65 = get("6.5s")
    assert p65.save_if_record([1.0] * 10, root=tmp_path) is None
    assert not list(tmp_path.iterdir())


def test_the_loop_grades_a_family_child_and_refuses_a_tampered_one_before_evaluation():
    p = SMALL["6.4bs"]()
    seed = p.seed_program()
    better = p.seed_family("rich").replace("K = 64", "K = 12")
    tampered = seed.replace("STARTS = 4\n", "STARTS = 9\n")
    cfg = LoopConfig(islands=1, children_per_island=2, generations=1, budget_s=20.0, smoke_s=2.0, workers=3,
                     seed_programs=(seed,), reset_every=0, reflect_every=0, fitness="graded")
    st = Loop(p, ScriptedProposer([better, tampered]), cfg).run(log=lambda *_: None)
    kids = [q for q in st.programs if q.patch == "full"]
    assert len(kids) == 2
    good, bad = kids
    assert good.valid and p.check_program(good.code) is None and len(good.detail["cases"]) == p.CASES
    assert not bad.valid and "fixed part differs" in bad.reason
    seed_p = st.programs[0]
    assert seed_p.valid and seed_p.fitness == pytest.approx(-seed_p.detail["target_value"], abs=0.05)


# ---------------------------------------------------------------------------------------------------- hybrid mode (6.4bh)
def hybrid_ns(p):
    ns = {"__name__": "candidate"}
    exec(compile(p.seed_program(), "<hybrid>", "exec"), ns)
    return ns


def test_the_hybrid_seed_reproduces_the_base_score_and_a_correction_changes_it():
    import json

    p = get("6.4bh")
    rec = json.loads((s64.ROOT / s64.HYBRID_BASE).read_text())
    assert p.n == len(rec["heights"]) == 1200 and p.base_construction == rec["heights"]
    ns = hybrid_ns(p)
    zero = np.zeros(len(ns["init_params"](np.random.default_rng(0))))
    assert not zero.any()
    h = ns["family"](zero, p.n)
    assert np.array_equal(h, np.array(rec["heights"]))                    # all parameters 0: exactly the base
    v = ns["objective"](ns["project"](h))
    assert abs(v - rec["R_b_float"]) < 1e-9 and abs(v - p.base.evaluate(rec["heights"]).value) < 1e-9
    assert abs(v - p.base_value) < 1e-9 and abs(float(p.certify(rec["heights"])) - v) < 1e-9
    assert abs(ns["objective"](ns["project"](ns["family"](zero, 2 * p.n))) - v) < 1e-9    # resampled to 2n: the same f
    for k in (0, 5, 10):
        moved = zero.copy()
        moved[k] = 0.05
        assert abs(ns["objective"](ns["project"](ns["family"](moved, p.n))) - v) > 1e-6
    h[:] = 0.0                                                            # the family's copy, not the fixed base
    assert np.array_equal(ns["base_heights"](p.n), np.array(rec["heights"]))


def test_the_hybrid_fixed_part_is_immutable_and_only_base_heights_is_added_to_the_helpers():
    p = get("6.4bh")
    code = p.seed_program()
    first = repr(p.base_construction[1])
    assert code.count(first) == 1
    assert "fixed part differs" in p.check_program(code.replace(first, repr(p.base_construction[1] + 1e-12)))
    view = p.program_view(code)
    assert "BASE_HEIGHTS" not in view and "base_heights(n)" in view
    for line, why in (("BASE_HEIGHTS = (1.0,) * 1200\n", "assigns the fixed part's name BASE_HEIGHTS"),
                      ("def base_heights(n):\n    return np.ones(n)\n", "redefines the fixed part's base_heights"),
                      ("Q = BASE_CACHE\n", "uses the fixed part's BASE_CACHE")):
        reason = p.check_program(p.compose(line + view))
        assert reason and why in reason, reason
    plain = get("6.4bs")                                                  # no base in the plain problem's fixed part
    assert "never defines" in plain.check_program(plain.compose(view))
    assert plain.for_seed_variant("hybrid").key == "6.4bh" and plain.for_seed_variant("rich") is plain
    assert "hybrid" in s64.SEED_VARIANTS and "hybrid" not in plain.seed_families


def test_the_hybrid_program_passes_the_sandbox_and_starts_from_the_base():
    p = get("6.4bh")
    ev = Evaluator(p, budget_s=20.0, smoke_s=5.0)(p.seed_program(), {"n": p.n, "evals": 1500}, 4400)
    assert ev.score.valid and ev.stage == "full" and len(ev.construction["construction"]) == p.n
    assert ev.score.value <= p.base_value + 1e-12 and abs(ev.score.value - p.base_value) < 1e-6
    assert ev.construction["stats"]["start_values"][0] == pytest.approx(p.base_value, abs=1e-9)


def test_the_hybrid_prompt_explains_base_and_correction_and_its_noise_floor_fits_the_gap():
    p = get("6.4bh")
    parent = Program(0, p.seed_program(), 0, None, 0, fitness=-p.base_value, value=p.base_value)
    text = prompts.build(p, parent, [], best_value=p.base_value, substantive=True, tried=["x"], max_prompt_tokens=3800)
    assert "HYBRID MODE" in text and "base_heights(n)" in text and "CORRECTION" in text and "1.4579982523" in text
    assert "BASE_HEIGHTS" not in text and "EVOLVE-BLOCK" not in text and "60000 family calls" in text
    assert "Keep base_heights(n)" in p.answer_instruction(40.0, False)
    assert 0 < p.grade_noise < 1e-4 < p.base_value - 1.4557               # a gain towards the record can clear it
    assert Benchmark(p).noise == p.grade_noise and get("6.4bs").grade_noise == 0.004



# ------------------------------------------------------------------- 6.5 hybrid mode (6.5h): build on an existing solution
def test_the_65_hybrid_seed_reproduces_the_base_score_and_a_correction_changes_it():
    import json

    p = get("6.5h")
    rec = json.loads((s64.ROOT / e65.HYBRID_BASE).read_text())
    full = e65.normalised_heights(rec)
    assert len(full) == 2400 and full[0::2] == full[1::2]                 # a 1200-step function on 2400 steps
    assert p.n == len(p.base_construction) == 1200 and p.base_construction == full[0::2]
    assert min(full) >= 0 and max(full) <= 1 and sum(full) == 1200 and p.certify(full) == p.certify(p.base_construction)
    ns = hybrid_ns(p)
    zero = np.zeros(len(ns["init_params"](np.random.default_rng(0))))
    assert not zero.any()
    h = ns["family"](zero, p.n)
    assert np.array_equal(h, np.array(p.base_construction))               # all parameters 0: exactly the base
    v = ns["objective"](ns["project"](h))
    assert abs(v - rec["bound_float"]) < 1e-12 and abs(v - p.base.evaluate(full).value) < 1e-12
    assert abs(v - p.base_value) < 1e-12 and p.best_known == pytest.approx(rec["bound_float"], abs=1e-15)
    assert abs(ns["objective"](ns["project"](ns["family"](zero, 2 * p.n))) - v) < 1e-12    # resampled to 2n: the same f
    for k in (0, 5, 8, 11):
        moved = zero.copy()
        moved[k] = 0.05
        hk = ns["project"](ns["family"](moved, p.n))
        assert abs(ns["objective"](hk) - v) > 1e-7                       # a correction changes the score ...
        assert hk.min() >= 0 and hk.max() <= 1 and abs(hk.mean() - 0.5) < 1e-12    # ... and stays admissible
        assert admissible(ns["finalize"](hk))
    h[:] = 0.0                                                            # the family's copy, not the fixed base
    assert np.array_equal(ns["base_heights"](p.n), np.array(p.base_construction))


def test_the_65_hybrid_is_a_seed_variant_of_65s_with_an_immutable_base():
    import importlib.util

    p, plain = get("6.5h"), get("6.5s")
    assert plain.for_seed_variant("hybrid").key == "6.5h" and plain.for_seed_variant("rich") is plain
    assert "hybrid" in e65.SEED_VARIANTS and "hybrid" not in plain.seed_families and "hybrid_ttt" not in e65.SEED_VARIANTS
    spec = importlib.util.spec_from_file_location("run_discovery", s64.ROOT / "scripts/run/run_discovery.py")
    rd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rd)
    q = rd.variant_problem(plain, "problem:hybrid")
    assert q.key == "6.5h" and rd.seed_programs(q, "problem:hybrid") == (p.seed_program(),)
    code = p.seed_program()
    assert p.check_program(code) is None
    first = repr(p.base_construction[7])
    assert code.count(first) >= 1
    assert "fixed part differs" in p.check_program(code.replace(first, repr(p.base_construction[7] + 1e-12), 1))
    view = p.program_view(code)
    assert "BASE_HEIGHTS" not in view and "base_heights(n)" in view
    assert "never defines" in plain.check_program(plain.compose(view))
    reason = p.check_program(p.compose("BASE_HEIGHTS = (0.5,) * 1200\n" + view))
    assert reason and "assigns the fixed part's name BASE_HEIGHTS" in reason
    assert p.check_program(p.compose(view.replace("base_heights(n) * scale", "base_heights(n) * scale ** 2"))) is None


def test_the_65_hybrid_program_passes_the_sandbox_and_starts_from_the_base():
    p = get("6.5h")
    ev = Evaluator(p, budget_s=20.0, smoke_s=5.0)(p.seed_program(), {"n": p.n, "evals": 1500}, 4400)
    assert ev.score.valid and ev.stage == "full" and len(ev.construction["construction"]) == p.n
    assert ev.score.value <= p.base_value + 1e-10 and abs(ev.score.value - p.base_value) < 1e-8
    assert ev.construction["stats"]["start_values"][0] == pytest.approx(p.base_value, abs=1e-12)


def test_the_65_hybrid_prompt_and_noise_floor():
    p = get("6.5h")
    parent = Program(0, p.seed_program(), 0, None, 0, fitness=-p.base_value, value=p.base_value)
    text = prompts.build(p, parent, [], best_value=p.base_value, substantive=True, tried=["x"], max_prompt_tokens=3800)
    assert "HYBRID MODE" in text and "base_heights(n)" in text and "CORRECTION" in text and "0.3808728433" in text
    assert "BASE_HEIGHTS" not in text and "EVOLVE-BLOCK" not in text and f"{p.evals} family calls" in text
    assert "Keep base_heights(n)" in p.answer_instruction(40.0, False)
    assert 0 < p.grade_noise < 1e-7 and Benchmark(p).noise == p.grade_noise and get("6.5s").grade_noise == 1e-4


def test_the_65_hybrid_random_control_corrects_the_base_and_its_children_run():
    p = get("6.5h")
    texts = control_blocks(p, "random", seed=7, rounds=3)
    assert all("base_heights(n)" in t for t in texts)
    for t in texts:
        block = t.split("```python\n", 1)[1].rsplit("```", 1)[0]
        assert p.check_program(p.compose(block)) is None
        out = run_inline(p, block, opts={"n": p.n, "evals": 150})
        sc = p.evaluate(out)
        assert sc.valid and admissible(out["construction"]) and out["describe"].startswith(("base", "the parent's family"))

# ------------------------------------------------------------------------- the structured-search control (family_control.py)
def family_archive(p: StructuredFamily) -> list[Program]:
    """The problem's seed families as valid archive programs, with their parameter counts recorded as graded mode does."""
    out = []
    for i, variant in enumerate(p.seed_families):
        code = p.seed_program(variant)
        ns = {"__name__": "candidate"}
        exec(compile(code, "<c>", "exec"), ns)
        k = len(ns["init_params"](np.random.default_rng(0)))
        out.append(Program(i, code, 0, None, 0, fitness=-1.5 - i, value=1.5 + i,
                           detail={"cases": [{"detail": {"n_params": k}}]}))
    return out


def control_blocks(p, mode, seed, rounds=12, archive=None):
    from medha.discovery.family_control import FamilyControlProposer

    fc = FamilyControlProposer(p, mode, seed=seed)
    archive = archive if archive is not None else family_archive(p)
    texts = []
    for j in range(rounds):
        fc.set_context([archive[j % len(archive)]] * 2, archive)
        answers = fc.propose(["prompt a", "prompt b"])
        assert all(a.model == f"family-control-{mode}" and a.tokens == 0 for a in answers)
        texts += [a.text for a in answers]
    return texts


@pytest.mark.parametrize("key, mode", [("6.4bs", "random"), ("6.5s", "random"), ("6.4bh", "random"),
                                       ("6.5h", "random"), ("6.4bs", "parent-mix"), ("6.5s", "parent-mix")])
def test_family_control_proposals_parse_pass_the_frame_check_differ_and_are_deterministic(key, mode):
    p = get(key)
    texts = control_blocks(p, mode, seed=3)
    parent_view = p.program_view(p.seed_program())
    codes = []
    for t in texts:
        code, patch, why = prompts.extract(t, parent_view, entry=p.editable_entry)
        assert code is not None and patch == "full" and why == "", t
        prog = p.program_from_view(code)
        assert p.check_program(prog) is None, (p.check_program(prog), code)
        assert block_lines(prog) <= 80 and "def search(" not in code
        codes.append(" ".join(code.split("\n", 1)[1].split()))          # without the numbered header comment
    assert len(set(codes)) == len(codes)                                  # every child a different family
    assert control_blocks(p, mode, seed=3) == texts                       # deterministic per seed
    assert control_blocks(p, mode, seed=4) != texts
    if mode == "parent-mix":
        assert any("parent-mix of programs" in t and "def A_family(" in t and "def B_family(" in t for t in texts)
    elif key not in ("6.4bh", "6.5h"):
        assert any("def P_family(" in t for t in texts)                   # some children build on the parent
        assert any("symmetric" in t for t in texts) and any("np.interp(" in t or "pw_linear(" in t for t in texts)
    else:
        assert all("base_heights(n)" in t for t in texts if "def P_family(" not in t)


@pytest.mark.parametrize("key, mode", [("6.4bs", "random"), ("6.4bs", "parent-mix"), ("6.5s", "random")])
def test_family_control_children_run_in_the_engine(key, mode):
    p = SMALL[key]()
    p.evals = 200                                                        # only that they run, not how well they fit
    for t in control_blocks(p, mode, seed=5, rounds=6, archive=family_archive(get(key))):
        block = t.split("```python\n", 1)[1].rsplit("```", 1)[0]
        out = run_inline(p, block, opts={"n": 40, "evals": 200})
        assert p.evaluate(out).valid and len(out["params"]) <= 64 and out["describe"]


def test_the_loop_gives_the_family_control_its_parents_and_its_children_pass_the_checks():
    from medha.discovery.family_control import FamilyControlProposer
    from medha.discovery.loop import Child
    from medha.discovery.state import RunState

    p = get("6.4bs")
    archive = family_archive(p)
    fc = FamilyControlProposer(p, "random", seed=1)
    seen = []
    fc.set_context = lambda parents, arch: (seen.append(([q.id for q in parents], [q.id for q in arch])),
                                            FamilyControlProposer.set_context(fc, parents, arch))
    loop = Loop(p, fc, LoopConfig(islands=1, children_per_island=2, generations=1, reset_every=0, reflect_every=0))
    st = RunState(p.key, 1, 1, programs=list(archive))
    kids = loop.node_check(st, loop.node_propose(st, [Child(0, 2, prompt="a"), Child(0, 0, prompt="b")]))
    assert seen == [([2, 0], [0, 1, 2])]                                 # each child's parent; the archive, best first
    assert all(k.code and not k.reason and p.check_program(k.code) is None for k in kids)
    assert kids[0].model == "family-control-random" and kids[0].code != kids[1].code


def test_family_control_refuses_a_problem_that_is_not_a_structured_family():
    from medha.discovery.family_control import FamilyControlProposer

    with pytest.raises(ValueError, match="structured-family"):
        FamilyControlProposer(get("6.2"), "random")
    with pytest.raises(ValueError, match="mode"):
        FamilyControlProposer(get("6.4bs"), "llm")


# --------------------------------------------- more structured families (6.2s, 6.3s, 6.6s): does the method generalise?
from medha.discovery.problems import autocorrelation_family as a62                    # noqa: E402
from medha.discovery.problems import min_autocorrelation_family as m66                # noqa: E402
from medha.discovery.problems import second_autocorrelation_family as q63             # noqa: E402

MORE = {"6.2s": (a62, a62.AutocorrelationFamily62, "min", 1.5027571268),
        "6.3s": (q63, q63.SecondAutocorrelationFamily63, "max", 0.9613352427),
        "6.6s": (m66, m66.MinAutocorrelationFamily66, "max", 0.410346381562)}


@pytest.mark.parametrize("key", sorted(MORE))
def test_more_families_are_registered_and_their_seeds_parse_and_pass_the_frame_check(key):
    mod, cls, direction, _ = MORE[key]
    p = get(key)
    assert isinstance(p, cls) and p.direction == direction == p.base.direction and supports_grading(p)
    assert {"simple", "rich"} <= set(p.seed_families) and p.grade_noise > 0
    for variant in p.seed_families:
        code = p.seed_program(variant)
        compile(code, "<seed>", "exec")
        assert p.check_program(code) is None, (key, variant)
        assert p.program_from_view(p.program_view(code)) == code
        ns = {"__name__": "candidate"}
        exec(compile(code, "<c>", "exec"), ns)
        assert 1 <= len(ns["init_params"](np.random.default_rng(0))) <= 64
    assert block_lines(p.seed_program()) <= 20
    tampered = p.seed_program().replace("EVALS_DEFAULT = 200000\n", "EVALS_DEFAULT = 900000\n")
    assert "fixed part differs" in p.check_program(tampered)
    assert "fixed part's objective" in p.check_program(
        p.seed_program().replace("    u = unit(n)\n", "    u = unit(n)\n    q = objective(u)\n", 1))
    if key == "6.6s":
        assert "fixed part's lags" in p.check_program(
            p.seed_program().replace("    u = unit(n)\n", "    u = unit(n)\n    q = lags(u, 3)\n", 1))


@pytest.mark.parametrize("mod", [a62, q63, m66])
def test_more_smoothed_objectives_have_the_exact_gradient_and_tend_to_the_score(mod):
    ns: dict = {}
    exec("import math\nimport numpy as np\n" + mod.OBJECTIVE, ns)
    rng = np.random.default_rng(3)
    v = rng.random(45) + 0.3
    v[3] = -0.4                                                           # project() handles a sign change
    h = ns["project"](v)
    for beta in (5.0, 300.0):
        f, g = ns["smooth"](h, beta)
        num = np.array([(ns["smooth"](h + 1e-6 * e, beta)[0] - ns["smooth"](h - 1e-6 * e, beta)[0]) / 2e-6
                        for e in np.eye(45)])
        assert np.abs(num - g).max() <= 1e-5 * np.abs(g).max()
    v = ns["objective"](h)
    f_sharp, _ = ns["smooth"](h, 1e7)
    assert v - 1e-12 <= f_sharp <= v + 1e-6


@pytest.mark.parametrize("key", sorted(MORE))
def test_more_families_fit_and_certify_exactly_through_the_base_problem(key):
    mod, cls, direction, _ = MORE[key]
    p = cls(n=80, evals=3000)
    sign = -1.0 if direction == "max" else 1.0                            # the engine minimises minus a maximised score
    a = run_inline(p, p.seed_family(), seed=5)
    b = run_inline(p, p.seed_family(), seed=5)
    assert a["construction"] == b["construction"] and a["params"] == b["params"]     # deterministic
    st = a["stats"]
    assert st["n"] == 80 and st["evals"] <= 3000 + 200 and not st["time_capped"]
    s = p.evaluate(a)
    assert s.valid and s.value == p.base.evaluate(a["construction"]).value
    assert abs(s.value - sign * st["value"]) < 1e-9
    assert p.better(s.value, p.worst_value) and abs(float(p.certify(a)) - s.value) < 1e-9
    shown = p.diagnostics(a)
    assert "fitted params" in shown and f"{sign * st['start_values'][0]:.7g}" in shown
    if key == "6.6s":
        assert a["construction"]["steps_per_unit"] == 64 and len(a["construction"]["heights"]) == 80
    grade = p.grade([{"valid": True, "value": s.value}, {"valid": False, "value": math.nan}])
    assert grade == pytest.approx(-sign * (s.value + p.worst_value) / 2)  # higher is better either way


@pytest.mark.parametrize("key", sorted(MORE))
def test_more_rich_families_grade_clearly_better_than_the_simple_seed(key):
    # calibration in small: the full one (n 500-600, 200000 calls, 4 seed sets) is in each module's docstring
    _, cls, _, record = MORE[key]
    p = cls(n=100, evals=40000)
    grades = {}
    for variant in ("simple", "rich"):
        ns = {"__name__": "candidate"}
        exec(compile(p.seed_program(variant), "<c>", "exec"), ns)
        rows = [{"valid": True, "value": p.evaluate(ns["search"](c.start, 30.0, c.seed)).value} for c in p.benchmark()]
        grades[variant] = p.grade(rows)
    assert grades["rich"] > grades["simple"] + 5 * p.grade_noise, grades
    assert not p.beats(abs(grades["rich"]))                                # the family level stays below the record
    assert p.best_known == pytest.approx(record, abs=1e-6) or key == "6.2s"


def test_more_families_run_in_the_sandbox_and_prompt_the_objective_and_the_api(tmp_path):
    p = m66.MinAutocorrelationFamily66(n=80, evals=1500)
    ev = Evaluator(p, budget_s=20.0, smoke_s=5.0)(p.seed_program(), {"n": 80, "evals": 1500}, 2)
    assert ev.score.valid and ev.stage == "full" and ev.construction["construction"]["steps_per_unit"] == 64
    assert p.save_if_record(ev.construction, root=tmp_path) is None and not list(tmp_path.iterdir())
    for key, words in (("6.2s", ("autoconvolution", "1.50286", "absolute value")),
                       ("6.3s", ("as LARGE as", "0.9613352", "minimises -Q")),
                       ("6.6s", ("as LARGE as", "0.4103464", "1.25", "minimises -R"))):
        q = get(key)
        block = q.prompt_block()
        assert "family(params, n) -> heights" in block and "init_params(rng) -> list" in block and "pw_linear" in block
        assert "200000 family calls" in block and all(w in block for w in words), key
        parent = Program(0, q.seed_program(), 0, None, 0, fitness=0.5, value=0.5)
        text = prompts.build(q, parent, [], best_value=0.5, substantive=True, tried=["x"], max_prompt_tokens=3800)
        assert "def family(params, n)" in text and "EVOLVE-BLOCK" not in text and "def search(" not in text


# ---------------------------------------------------------------------------------------------------- hybrid-aware promotion
def _lbfgs_script():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts/eval/lbfgs_6_4.py"
    spec = importlib.util.spec_from_file_location("lbfgs_6_4_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_in_process_refinement_is_the_scripts_routine_bit_for_bit():
    from medha.discovery.problems import signed_refine

    script = _lbfgs_script()
    a0 = np.random.default_rng(5).uniform(0.2, 1.0, 48)
    betas = np.geomspace(30, 1e6, 5)
    x1, r1 = script.run(a0, 1e9, betas, 25, 0, 2, 0.05, 3e3, False, log=lambda s: None)
    x2, r2, done = signed_refine.run(a0, betas, 25, 0, 2, 0.05, 3e3, False)
    assert done == 2 and r1 == r2 and np.array_equal(x1, x2)


def test_resample_keeps_the_step_function():
    from medha.discovery.problems.signed_refine import resample

    h = np.random.default_rng(1).standard_normal(40) + 1.0
    assert np.array_equal(resample(h, 80), np.repeat(h, 2)) and np.array_equal(resample(h, 40), h)
    r = resample(h, 60)                                   # cell averages: the same integral
    assert r.size == 60 and r.mean() == pytest.approx(h.mean(), rel=1e-12)


def test_refine_is_deterministic_never_worse_and_certified():
    p = SMALL["6.4bs"]()
    h = list(np.random.default_rng(2).uniform(0.3, 1.0, 60))
    a = p.refine(h, n=120, iters=20, cycles=1)
    b = p.refine(h, n=120, iters=20, cycles=1)
    assert a["heights"] == b["heights"] and a["value"] == b["value"] and a["n"] == 120 and a["lbfgs_steps"] > 0
    assert a["value"] <= a["start_value"] + 1e-12 and a["value"] < a["from_value"]
    assert a["value"] == float(p.certify(a["heights"])) and a["value"] == pytest.approx(a["value_float"], rel=1e-12)
    assert p.can_refine and not get("6.5s").can_refine and get("6.5s").refine(h, 120, 20, 1) is None
    assert p.refine([0.0] * 10, 20, 5, 0) is None                       # an invalid construction: nothing to refine


def test_refine_config_is_validated_and_needs_a_refiner():
    with pytest.raises(ValueError):
        LoopConfig(refine_k=-1)
    with pytest.raises(ValueError):
        LoopConfig(refine_k=1, refine_iters=0)
    with pytest.raises(ValueError, match="refiner"):
        Loop(get("6.5s"), ScriptedProposer(["x"]), LoopConfig(refine_k=1))


def test_the_loop_refines_the_best_child_records_it_and_selection_sees_the_refined_fitness():
    from medha.discovery import grading, select

    p = SMALL["6.4bs"]()
    seed = p.seed_program()
    child = p.seed_family("rich").replace("K = 64", "K = 12")
    cfg = LoopConfig(islands=1, children_per_island=1, generations=1, budget_s=20.0, smoke_s=2.0, workers=1,
                     seed_programs=(seed,), reset_every=0, reflect_every=0, fitness="graded", selection="puct",
                     refine_k=1, refine_n=160, refine_iters=20, refine_cycles=1)
    st = Loop(p, ScriptedProposer([child]), cfg).run(log=lambda *_: None)
    kid = next(q for q in st.programs if q.patch == "full")
    ref = next(q for q in st.programs if q.patch == "promoted")
    assert kid.valid and ref.parent == kid.id and ref.code == kid.code and ref.generation == kid.generation
    v = ref.detail["refined_value"]
    assert ref.fitness == -v and ref.value == kid.value and ref.detail[grading.REFINED_KEY] == kid.fitness
    assert grading.comparable_fitness(ref) == kid.fitness and grading.comparable_fitness(kid) == kid.fitness
    assert kid.detail["refined_value"] == v and kid.detail["refined_program"] == ref.id and kid.detail["refined_n"] == 160
    assert v < kid.detail["target_value"] and kid.children == 0             # a copy is not an offspring
    row = st.history[-1]
    assert row["refined"][0]["refined_value"] == v and row["best"] == st.best_value == v
    assert st.best_program == ref.id and len(st.best_construction) == 160
    assert float(p.certify(st.best_construction)) == v
    assert select.puct_parents(st, 1)[0].id == ref.id                      # selection ranks the refined family first


def test_puct_and_parent_comparisons_stay_in_one_unit_under_refinement():
    from medha.discovery import grading, select
    from medha.discovery.state import RunState

    st = RunState("6.4bs", 0, 1)
    st.programs = [Program(0, "s", 0, None, 0, fitness=-1.50, value=-1.50, patch="seed"),
                   Program(1, "c", 0, 0, 0, fitness=-1.49, value=-1.49, detail={"refined_fitness": -1.46}),
                   Program(2, "c", 0, 1, 0, fitness=-1.46, value=-1.49, patch="promoted",
                           detail={"unrefined_fitness": -1.49, "refined_value": 1.46, "refined": 1}),
                   Program(3, "g", 0, 2, 1, fitness=-1.48, value=-1.48)]
    n, m, t = select.puct_stats(st)
    assert m == {0: -1.46}         # the refined child counts refined; an unrefined child sets no refined parent's Q
    assert t == 2 and n[2] == 1 and n[0] == 2              # the copy is not an expansion; its child is
    assert grading.beat_parent(st, st.programs[3], 0.0)    # -1.48 against the copy's grade -1.49, not -1.46
    plain = RunState("x", 0, 1)
    plain.programs = [Program(0, "s", 0, None, 0, fitness=1.0, patch="seed"), Program(1, "c", 0, 0, 0, fitness=0.5)]
    assert select.puct_stats(plain)[1] == {0: 0.5}         # without refinement: the plain m(s)


# ---------------------------------------------------------------------------------------------------- cross-seed ideas
BLOCK_WITH_FEATURES = '''K = 12


def family(params, n):
    u = unit(n)
    left = cos_series(u, params[:8])
    w = np.exp(params[8])
    h = np.where(u < 0.5, left, 0.5 * left) - bump(u, params[9], w) + softplus(params[10]) * edge(u, params[11])
    return h


def init_params(rng):
    return [1.0] + [0.0] * 11


def describe():
    return "split cosine body with a dip"
'''


def test_idea_features_are_read_from_syntax_only():
    from medha.discovery import ideas

    f = ideas.features(BLOCK_WITH_FEATURES)
    for want in ("cos_series", "bump", "edge", "softplus", "a negative bump (a dip of fitted position and width)",
                 "separate expressions on the two halves of the domain (asymmetric)",
                 "positive quantities reparametrised (exp / softplus)"):
        assert want in f, (want, f)
    assert ideas.literal_describe(BLOCK_WITH_FEATURES) == "split cosine body with a dip"
    assert ideas.features("def (") == ["(does not parse)"]


def test_a_run_summary_follows_the_record_lineage_and_its_notes_carry_no_code():
    from dataclasses import asdict

    from medha.discovery import ideas

    p = get("6.4bs")
    seed = p.seed_program("rich")
    child = p.compose(BLOCK_WITH_FEATURES)
    case = {"cases": [{"detail": {"n": 600, "n_params": 12, "negative": 0.2}}]}
    progs = [Program(0, seed, 0, None, 0, fitness=-1.499, patch="seed", detail=dict(case)),
             Program(1, child, 0, 0, 1, fitness=-1.485, patch="diff", detail={**case, "idea": "Split the body; add a dip"}),
             Program(2, seed.replace("0.3 *", "0.2 *"), 0, 0, 1, fitness=-1.495, patch="diff",
                     detail={**case, "idea": "Narrower starts"})]
    state = {"problem": "6.4bs", "seed": 7, "generation": 2, "seed_grade": -1.499, "best_program": 1,
             "best_value": 1.48, "programs": [asdict(q) for q in progs]}
    r = ideas.summarise_run(state, name="runA", view=p.program_view, refined={"value": 1.4571, "n": 1200},
                            seed_describe=[ideas.literal_describe(b) for b in s64.SEED_VARIANTS.values()])
    fam = r["record_family"]
    assert r["record_program"] == 1 and r["best_graded_program"] == 1 and r["record_n"] == 600
    assert [s["id"] for s in fam["lineage"]] == [0, 1] and fam["lineage"][1]["idea"] == "Split the body; add a dip"
    assert fam["describe"] == "split cosine body with a dip" and fam["n_params"] == 12
    assert [x["idea"] for x in r["top_ideas"]] == ["Split the body; add a dip", "Narrower starts"]
    notes = ideas.compose_notes([r, dict(r, seed=8)])
    text = "\n".join(notes)
    assert "1.4571000 at n = 1200" in text and "Narrower starts" in text and "mean fitted score 1.49500" in text
    assert "Shared by every run's best family: cos_series" in text
    for code in ("def ", "return ", "params[", "np.", "init_params(", "```"):
        assert code not in text, code


def test_the_rich_ideas_variant_is_6_4bs_with_the_committed_notes_in_its_prompt():
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    p = get("6.4bs").for_seed_variant("rich_ideas")
    assert isinstance(p, s64.SignedAutocorrelationIdeas64b) and p.key == "6.4bs" and p.prefix == get("6.4bs").prefix
    assert p.seed_program() == get("6.4bs").seed_program("rich") and p.check_program(p.seed_program()) is None
    assert p.ideas_source == s64.IDEAS_PATH and len(p.ideas["runs"]) == 3 and p.grade_noise == get("6.4bs").grade_noise
    block = p.prompt_block()
    assert s64.IDEAS_HEADER in block and all(n in block for n in p.ideas["notes"])
    assert "1.4569358" in block and "def family" not in block.split(s64.IDEAS_HEADER)[1]
    assert len("\n".join(p.ideas["notes"])) < 3500                         # a few hundred tokens, never cut
    spec = importlib.util.spec_from_file_location("run_discovery", root / "scripts/run/run_discovery.py")
    rd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rd)
    vp = rd.variant_problem(get("6.4bs"), "problem:rich_ideas")
    assert isinstance(vp, s64.SignedAutocorrelationIdeas64b)
    assert rd.seed_programs(vp, "problem:rich_ideas") == (p.seed_program(),)


def test_the_prepared_64b_script_parses_checks_files_and_never_matches_processes():
    import subprocess
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts/run/next_64b.sh"
    text = path.read_text()
    assert subprocess.run(["bash", "-n", str(path)], capture_output=True).returncode == 0
    for word in ("pgrep", "pkill", "ps aux", "killall"):
        assert word not in text, word
    for flag in ("--refine-k", "problem:rich_ideas", "lbfgs_6_4.py", "verify_6_4.py", "--mult 2"):
        assert flag in text, flag
