"""Cost estimation for GPU runs: plan, counting, extrapolation, pricing and budget caps."""

import json

import pytest
import torch

from medha.compute import Calibration, Estimator, ProfileStore, Step, Workload, flavor, rung
from medha.compute.profile import BackboneCounter, CountingBackend
from medha.compute.replay import _affine, standin_cortex
from medha.compute.timing import SCENARIOS, TimeModel


def test_plan_argv_matches_scripts():
    s = Step("bench", "qwen3-4b", (0, 1), bench="autonomy", cycles=10, budget=20)
    assert s.argv()[:6] == ["python", "scripts/run/validate_at_scale.py", "--model", "qwen3-4b", "--bench", "autonomy"]
    assert "--cycles" in s.argv() and s.argv()[s.argv().index("--seeds") + 1:][:2] == ["0", "1"]
    c = Step("cac", "qwen3-4b", (0,), grammar="iid", all_leads=True)
    assert "--all-leads" in c.argv() and c.out.endswith("colab-iid-all")
    assert [a for a, _ in c.units()] == ["cac", "exemplars", "everything", "matched"]
    assert rung("rung1").models() == ["qwen3-4b", "gemma4-e4b"]


def test_open_rung_runs_the_unboundedness_test_with_its_controls():
    """The open-ended rung: every surviving lead, against memory without abstraction and compute-matched sampling."""
    import subprocess
    import sys

    gate, step = rung("open").steps
    assert gate.kind == "gate" and gate.preset == step.preset == "kaggle"   # the pre-registered gate comes first
    argv = step.argv()
    arms = ["cac", "exemplars", "matched", "frozen"]
    assert {"--open", "--all-leads"} <= set(argv) and argv[argv.index("--arms") + 1:][:4] == arms
    assert [a for a, _ in step.units()] == arms
    assert step.profile_key("cac").endswith("|open|cac") and step.out.endswith("-open")
    # the runner accepts exactly these flags
    out = subprocess.run([sys.executable, *argv[1:argv.index("--out")], "--help"], capture_output=True, text=True)
    assert out.returncode == 0 and "--open" in out.stdout
    (facts,) = rung("facts-fair").steps
    assert facts.bench == "facts" and facts.writes >= 10 and len(facts.seeds) >= 2


def test_scale_up_changes_only_the_model_and_the_model_is_what_runs():
    """open-8b and open-14b are the open rung with another model: same preset, arms, seeds and grammar. The
    model is passed explicitly (the preset alone would run Qwen3-4B while the cost model priced 8B)."""
    base = rung("open").steps
    for name, hf in (("open-8b", "Qwen/Qwen3-8B"), ("open-14b", "Qwen/Qwen3-14B")):
        steps = rung(name).steps
        assert [s.kind for s in steps] == [s.kind for s in base]
        for s, b in zip(steps, base, strict=True):
            assert (s.preset, s.arms, s.seeds, s.grammar, s.open_ended) == (b.preset, b.arms, b.seeds, b.grammar,
                                                                           b.open_ended)
            argv = s.argv()
            assert argv[argv.index("--model") + 1] == hf
            assert s.out != b.out and s.profile_key("cac") == b.profile_key("cac")   # same workload, own results
    # 4B keeps its CAC paths; the open rung's gate measures the open-ended stream, so it has its own file
    assert rung("open").steps[0].out == "results/cac/gate_kaggle_open.json"
    assert rung("open").steps[1].out == "results/cac/kaggle-growing-all-open"


def test_generation_only_rungs_are_fitted_on_vllm_memory_not_training_memory():
    from pathlib import Path

    est = Estimator(ProfileStore(Path(__file__).resolve().parents[1] / "infra/hf/workloads.json"))
    assert est.fits(rung("open-8b"), flavor("colab-l4"))[0]          # 16.4 GB of weights on a 24 GB L4
    assert not est.fits(rung("open-14b"), flavor("colab-l4"))[0]
    assert est.fits(rung("open-14b"), flavor("thunder-a6000"))[0]
    assert not est.fits(rung("rung2"), flavor("colab-l4"))[0]         # training Gemma 12B still needs more
    # Kaggle's two T4s: vLLM splits what one cannot hold; training never splits
    ok, note = est.fits(rung("open-8b"), flavor("kaggle-t4"))
    assert ok and "tensor parallel" in note
    assert est.fits(rung("open-14b-awq"), flavor("kaggle-t4"))[0]
    assert not est.fits(rung("open-14b"), flavor("kaggle-t4"))[0]        # 30 GB of bf16 weights: no


def test_awq_ladder_uses_qwens_own_builds_which_pass_the_licence_gate():
    from medha.compute.models import MODELS
    from medha.cortex.pretrained.registry import open_model

    for size in ("4b", "8b", "14b"):
        (gate, cac) = rung(f"open-{size}-awq").steps
        hf = cac.argv()[cac.argv().index("--model") + 1]
        assert hf == f"Qwen/Qwen3-{size.upper()}-AWQ" and open_model(hf).license == "apache-2.0"
        assert MODELS[f"qwen3-{size}-awq"].weights_gb < 0.4 * MODELS[f"qwen3-{size}"].weights_gb
        assert gate.argv()[gate.argv().index("--model") + 1] == hf


def test_workload_arithmetic_keeps_token_cap():
    w = Workload(loads=1, fwd_calls=10, fwd_tokens=100, max_tokens=384)
    three = w.scaled(3)
    assert (three.loads, three.fwd_tokens, three.max_tokens) == (3, 300, 384)
    assert (w + w).fwd_calls == 20 and (w + w).max_tokens == 384


def test_extrapolation_is_exact_for_affine_work():
    f = lambda x: Workload(loads=1, fwd_tokens=500 + 30 * x, train_calls=60 * x, max_tokens=384)  # noqa: E731
    got = _affine(f(10), f(20), 10, 20, 300)
    assert (got.fwd_tokens, got.train_calls, got.loads, got.max_tokens) == (500 + 9000, 18000, 1, 384)


def test_backbone_counter_counts_grad_and_no_grad_passes():
    model, w = standin_cortex(max_len_bytes=64, mem_slots=16), Workload()
    idx = torch.randint(0, 256, (2, 8))
    with BackboneCounter(w):
        with torch.no_grad():
            model(idx)
        model.mem.values.requires_grad_(True)
        model(idx).sum().backward()
    assert (w.fwd_calls, w.fwd_tokens, w.train_calls, w.train_tokens) == (1, 16, 1, 16)
    assert w.backward_calls == 1
    model(idx)   # patch removed on exit
    assert w.fwd_calls + w.train_calls == 2


def test_counting_backend_records_generate_calls():
    class Echo:
        def generate(self, prompt, n, max_tokens, temperature):
            return [prompt] * n

    w = Workload()
    b = CountingBackend(Echo(), w)
    b.generate("abcd", 16, 384, 0.8)
    assert (w.gen_calls, w.gen_seqs, w.prompt_chars, w.max_tokens) == (1, 16, 4, 384)


def _store(tmp_path, step, w):
    store = ProfileStore(tmp_path / "w.json")
    for arm, _ in step.units():
        store.put(step.profile_key(arm), w)
    return store


def test_estimate_orders_scenarios_and_bills_per_minute(tmp_path):
    r = rung("calibrate")
    step = r.steps[0]
    store = _store(tmp_path, step, Workload(loads=1, fwd_calls=2000, fwd_tokens=200_000, train_calls=600,
                                            train_tokens=60_000, backward_calls=600))
    e = Estimator(store).estimate(r, flavor("l40sx1"))
    assert e.fits
    h = [e.hours(k) for k in SCENARIOS]
    assert h[0] < h[1] < h[2]
    assert e.usd("expected") == pytest.approx(round(e.hours("expected") * 60 + 0.4999) * 1.80 / 60, abs=0.031)
    assert e.timeout_hours(max_usd=1.0) <= 1.0 / 1.80 + 1e-9 or e.timeout_hours(max_usd=1.0) == 0.5


def test_memory_fit_rejects_31b_on_48gb_and_flags_idle_gpus(tmp_path):
    r = rung("rung3")
    est = Estimator(ProfileStore(tmp_path / "empty.json"))
    assert not est.estimate(r, flavor("l40sx1")).fits
    ok, note = est.fits(r, flavor("rtx-pro-6000x2"))
    assert ok and "idle" in note


def test_more_bandwidth_is_faster_for_small_batches():
    from medha.compute import model

    w = Workload(fwd_calls=1000, fwd_tokens=20_000)
    tm = TimeModel(SCENARIOS["expected"])
    assert tm.bench_seconds(w, model("qwen3-4b"), flavor("h200")) < tm.bench_seconds(w, model("qwen3-4b"), flavor("l4x1"))


def test_calibration_scales_bench_time(tmp_path):
    r = rung("calibrate")
    step = r.steps[0]
    store = _store(tmp_path, step, Workload(loads=1, fwd_calls=1000, fwd_tokens=50_000, train_calls=300,
                                            train_tokens=30_000))
    g = flavor("l40sx1")
    from medha.compute import model

    m = model("qwen3-4b")
    predicted = TimeModel(SCENARIOS["expected"]).bench_seconds(store.get(step.profile_key("cps")), m, g)
    res = tmp_path / "res"
    res.mkdir()
    for arm in ("cps", "cps-sft", "lora-replay"):
        (res / f"facts__{arm}__s0.json").write_text(json.dumps({"arm": arm, "final": {"seconds": 2 * predicted}}))
    cal = Calibration(tmp_path / "cal.json")
    assert cal.fit(res, g, m, step, store) == pytest.approx(2.0, rel=1e-6)
    before = Estimator(store).estimate(r, g)
    after = Estimator(store, Calibration(tmp_path / "cal.json")).estimate(r, g)
    assert after.calibrated and after.steps[0].seconds["expected"] == pytest.approx(2 * before.steps[0].seconds["expected"])


def test_job_boot_command_is_valid_shell_and_runs_the_rung():
    import importlib.util
    import shlex
    import subprocess
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("hf_job", Path(__file__).parents[1] / "scripts/infra/hf_job.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cmd = mod.boot_command("https://codeload.github.com/o/r/tar.gz/abc", "models,dev", "rung1", "rung1-l40sx1-x", "u/res")
    assert subprocess.run(["bash", "-n", "-c", cmd]).returncode == 0
    assert "execute --rung rung1 --run-name rung1-l40sx1-x --results-repo u/res" in cmd
    assert "urlretrieve('https://codeload.github.com/o/r/tar.gz/abc'" in shlex.split(cmd.split("python -c ")[1])[0]


def test_thinking_gates_fit_where_they_are_meant_to_run():
    """open-think fits one Kaggle session with room (two T4s, after the 9 Dec kill at 11.75 h on one);
    open-think-small fits a Colab L4 run: inside the ~5.3 h a GitHub job can watch it and under 8 units."""
    from pathlib import Path

    from medha.compute.runners.launch import RATES

    est = Estimator(ProfileStore(Path(__file__).resolve().parents[1] / "infra/hf/workloads.json"))
    assert est.estimate(rung("open-think"), flavor("kaggle-t4")).hours("pessimistic") < 11.75 - 2
    small = est.estimate(rung("open-think-small"), flavor("colab-l4")).hours("pessimistic")
    assert small < 5.3 and small * RATES["L4"] <= 10          # launch it with max_units 10
    base, think = rung("open-think-small").steps                       # its own no-thinking baseline first
    assert "--thinking" in think.argv() and "--thinking" not in base.argv()


def test_8b_thinking_gates_fit_where_they_are_meant_to_run():
    """Full-precision 8B fits a Kaggle session (two T4s) but not a watched Colab L4 run (about one reasoning answer
    fits its KV cache at a time); the 4-bit AWQ build fits a Colab L4 run under 8 units."""
    from pathlib import Path

    from medha.compute.runners.launch import RATES

    est = Estimator(ProfileStore(Path(__file__).resolve().parents[1] / "infra/hf/workloads.json"))
    full = rung("open-think-8b")
    assert est.estimate(full, flavor("kaggle-t4")).hours("pessimistic") < 11.75 - 2
    assert est.estimate(full, flavor("colab-l4")).hours("pessimistic") > 5.3        # Colab would refuse it
    awq = est.estimate(rung("open-think-8b-awq-small"), flavor("colab-l4")).hours("pessimistic")
    assert awq < 5.3 and awq * RATES["L4"] <= 9               # launch it with max_units 9
    for name, hf in (("open-think-8b", "Qwen/Qwen3-8B"), ("open-think-8b-awq-small", "Qwen/Qwen3-8B-AWQ")):
        base, think = rung(name).steps                       # a paired experiment: the same model, same tasks
        b, t = base.argv(), think.argv()
        assert "--thinking" not in b and "--thinking" in t and b[b.index("--model") + 1] == hf == t[t.index("--model") + 1]
        assert t[t.index("--baseline") + 1] == base.out and b[b.index("--max-tokens") + 1] == "1024"
        for argv in (b, t):
            assert argv[argv.index("--examples") + 1] == "8" and "--primitives" in argv and "--irreducible" in argv
            assert argv[argv.index("--k") + 1] == t[t.index("--k") + 1]
            assert argv[argv.index("--tasks") + 1] == t[t.index("--tasks") + 1]


def test_the_expert_iteration_pilot_fits_a_free_session_and_its_control_reuses_the_base():
    """compile-pilot (12 Dec): LoRA training on one GPU fits a T4 and a Colab L4 run under 8 units; the dreams
    control distils from the experience step's own replay and reuses its base scores, so both students are judged
    on the same tasks and the base is measured once."""
    from pathlib import Path

    from medha.compute.runners.launch import RATES

    est = Estimator(ProfileStore(Path(__file__).resolve().parents[1] / "infra/hf/workloads.json"))
    r = rung("compile-pilot")
    t4 = est.estimate(r, flavor("kaggle-t4"))
    assert t4.fits and t4.hours("pessimistic") < 11.75 - 2
    l4 = est.estimate(r, flavor("colab-l4")).hours("pessimistic")
    assert l4 < 5.3 and l4 * RATES["L4"] <= 9
    exp, ctl = r.steps
    assert (exp.corpus, ctl.corpus) == ("experience", "dreams") and ctl.base_from == exp.out
    a, b = exp.argv(), ctl.argv()
    assert "--replay-cycles" in a and "--run" not in a and a[a.index("--model") + 1] == "Qwen/Qwen3-4B"
    assert b[b.index("--run") + 1] == f"{exp.out}/replay/cac__s0.json"
    assert b[b.index("--base-report") + 1] == f"{exp.out}/report.json"
    assert a[a.index("--depths") + 1:a.index("--out")] == [str(d) for d in range(1, 9)]
    assert exp.profile_key("experience") != ctl.profile_key("dreams")


def test_the_multi_generation_run_is_priced_as_what_it_runs_and_fits_one_kaggle_session():
    """selfteach (12 Dec): generation 1's compile, then per later generation a CAC run with the student in the
    loop and a compile, then the frozen control's compile, all without evaluation, and one judge at the end."""
    import pytest
    from pathlib import Path

    est = Estimator(ProfileStore(Path(__file__).resolve().parents[1] / "infra/hf/workloads.json"))
    r = rung("selfteach")
    st = r.steps[0]
    parts = st.components()
    assert [p.kind for p in parts] == ["compile", "cac", "compile", "cac", "compile", "compile"]
    assert parts[0].cycles == 20 and parts[2].cycles == 10 and all(p.no_eval for p in parts if p.kind == "compile")
    assert parts[1].arms == ("cac",) and parts[1].cac_cycles == 10 and parts[1].open_ended and parts[1].all_leads
    t4 = est.estimate(r, flavor("kaggle-t4"))
    assert t4.fits and t4.hours("pessimistic") < 11.75 - 2
    pilot = est.estimate(rung("compile-pilot"), flavor("kaggle-t4")).hours("expected")
    assert pilot < t4.hours("expected") < 5 * pilot
    a = st.argv()
    assert a[1] == "scripts/run/run_selfteach.py" and a[a.index("--generations") + 1] == "3"
    assert a[a.index("--depths") + 1:a.index("--out")] == [str(d) for d in range(1, 11)]
    with pytest.raises(ValueError):
        st.profile_key("selfteach")


def test_certified_subject_edits_run_alone_on_the_facts_bench_and_fit_a_free_session():
    """facts-edit (12 Dec): only the new arm runs (CPS and LoRA were measured on the same facts that morning);
    its optimisation is counted (it goes through the cortex), so the price is not just the reads."""
    from pathlib import Path

    est = Estimator(ProfileStore(Path(__file__).resolve().parents[1] / "infra/hf/workloads.json"))
    r = rung("facts-edit")
    st = r.steps[0]
    assert st.units() == [("edit", 2)]
    a = st.argv()
    assert a[a.index("--arms") + 1:a.index("--out")] == ["edit"] and a[a.index("--bench") + 1] == "facts"
    assert est.workload(st, "edit", 2).backward_calls > 0
    t4 = est.estimate(r, flavor("kaggle-t4"))
    assert t4.fits and t4.hours("pessimistic") < 6
    assert rung("facts-fair").steps[0].units() == [("cps", 2), ("cps-sft", 2), ("lora-replay", 2)]  # unchanged


def test_the_four_leads_at_the_model_level_are_one_free_session_judged_on_the_same_tasks():
    """lead-students (12 Dec): a student per lead switched, each from its own no-LLM replay; every ablated
    student reuses the reference student's base scores, which the fingerprint allows only on the same tasks."""
    from pathlib import Path

    est = Estimator(ProfileStore(Path(__file__).resolve().parents[1] / "infra/hf/workloads.json"))
    r = rung("lead-students")
    arms = [s.replay_arm for s in r.steps]
    assert arms == ["reference", "no-knowledge", "no-policy", "no-amplification", "recency"]
    ref, rest = r.steps[0], r.steps[1:]
    assert not ref.base_from and "--base-report" not in ref.argv()
    for st in rest:
        a = st.argv()
        assert a[a.index("--replay-arm") + 1] == st.replay_arm and "--run" not in a
        assert a[a.index("--base-report") + 1] == f"{ref.out}/report.json"
        assert st.out == f"results/compile/qwen3-4b-experience-{st.replay_arm}"
    assert len({s.profile_key("experience") for s in r.steps}) == 5
    t4 = est.estimate(r, flavor("kaggle-t4"))
    assert t4.fits and t4.hours("pessimistic") < 11.75 - 2
