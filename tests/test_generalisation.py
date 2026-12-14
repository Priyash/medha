"""The generalisation study (14 Dec): the judge picks tasks no corpus program computes, a model-written solve counts as
taught, the random-program control is distilled and judged, the verdict is read on uncovered tasks, and the pooled
reader decides over seeds. The 12 Dec selfteach run passed overall while its students solved 1-2 of the 30
uncovered judge tasks, so these are the parts the next study rests on."""

import argparse
import importlib.util
import json
from pathlib import Path

import pytest

from medha.compounding.dsl import Task, TaskGenerator
from medha.compounding.expert import (contribution, covered, merge_records, select_judge_tasks,
                                      selfteach_verdict)

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


st = _load("run_selfteach", "scripts/run/run_selfteach.py")


def _task(name, pairs):
    return Task(name, (), [tuple(map(list, p)) for p in pairs[:2]], [tuple(map(list, p)) for p in pairs[2:]])


def test_a_solve_the_model_wrote_counts_as_taught():
    """Code-only solves (no step program) are run in the sandbox: a task they compute is covered."""
    rev = _task("r", [([1, 2, 3], [3, 2, 1]), ([5, 4], [4, 5]), ([7], [7])])
    other = _task("o", [([1, 2], [99, 98, 97])])
    rec = {"verified": [{"code": "def solve(xs):\n    return xs[::-1]\n", "program": []}]}
    assert covered([rev, other], rec) == [True, False]


def test_a_model_written_solve_may_use_primitives_and_library_helpers():
    sort_task = _task("s", [([3, 1, 2], [1, 2, 3]), ([2, 1], [1, 2])])
    double_task = _task("d", [([1, 2], [2, 4]), ([3], [6])])
    rec = {"verified": [{"code": "def solve(xs):\n    return sort(xs)\n", "program": []},
                        {"code": "def solve(xs):\n    return twice(xs)\n", "program": []}],
           "library": {"twice": {"code": "def twice(xs):\n    return [2 * x for x in xs]\n"}}}
    assert covered([sort_task, double_task], rec) == [True, True]


def test_a_crashing_input_does_not_hide_the_tasks_a_code_computes():
    ok = _task("ok", [([1, 2], [1, 2]), ([3], [3])])
    bad = _task("bad", [([], [0]), ([1], [1])])                          # xs[0] crashes on []
    rec = {"verified": [{"code": "def solve(xs):\n    assert xs[0] is not None\n    return xs\n", "program": []}]}
    assert covered([bad, ok], rec) == [False, True]


def test_merged_records_keep_every_records_library():
    a = {"verified": [], "cycles": [1], "library": {"f": {"code": "def f(x): return x"}}}
    b = {"verified": [], "cycles": [1], "library": {"g": {"code": "def g(x): return x"}}}
    assert set(merge_records([a, b])["library"]) == {"f", "g"}


def test_the_judge_tasks_are_chosen_by_coverage_before_any_model_is_scored():
    gen = TaskGenerator(3, grammar="iid", depth_cap=4)
    probe = TaskGenerator(3, grammar="iid", depth_cap=4)
    first = probe.task(1)                                                 # the first depth-1 task is "taught"
    rec = {"verified": [{"program": [str(s) for s in first.steps], "code": ""}]}
    tasks, flags = select_judge_tasks(gen, [1, 2], rec, uncovered=3, covered_n=1, pool=12)
    assert flags.count(False) == 6 and flags.count(True) >= 1          # depth 1 has the taught task
    assert flags == [c for c in covered(tasks, rec)]                    # the flags are the coverage
    assert [t.depth for t in tasks][:3] == [1, 1, 1]                    # uncovered first, depth by depth


def test_contribution_counts_who_found_each_solve():
    rec = {"verified": [{"source": "llm", "depth": 5, "program": []}, {"source": "symbolic", "depth": 3,
                                                                      "program": ["sort"]},
                        {"depth": 2, "program": ["sort"]}, {"depth": 7, "program": []}]}   # pre-14 Dec records
    assert contribution(rec) == {"llm": 2, "symbolic": 2, "llm_max_depth": 7}


def _scores(**solved):
    return {n: {"overall": sum(s) / len(s), "reach": 0, "solved": s} for n, s in solved.items()}


def test_the_verdict_on_uncovered_tasks_is_separate_from_overall():
    flags = [True, True, False, False, False, False]
    # g3 gains only on covered tasks: overall PASS, uncovered not
    sc = _scores(g1=[1, 0, 0, 0, 0, 0], g3=[1, 1, 1, 0, 0, 0], frozen=[0, 0, 0, 0, 0, 0],
                 dreams=[0, 0, 0, 0, 0, 0])
    v = selfteach_verdict(sc, ["g1", "g3"], covered_flags=flags)
    assert v["pass"] and v["uncovered"]["g3"] == 0.25 and v["growth_uncovered"]
    assert v["pass_uncovered"]
    sc["dreams"]["solved"] = [0, 0, 1, 0, 0, 0]                          # dreams as good: not beyond the DSL
    v = selfteach_verdict(sc, ["g1", "g3"], covered_flags=flags)
    assert not v["beats_dreams_uncovered"] and not v["pass_uncovered"]
    assert "pass_uncovered" not in selfteach_verdict(sc, ["g1", "g3"])   # the 12 Dec reading is unchanged


class Fake:
    def __init__(self):
        self.calls, self.replays = [], []

    def __call__(self, argv):
        self.calls.append(argv)
        out = Path(argv[argv.index("--out") + 1])
        out.mkdir(parents=True, exist_ok=True)
        if argv[0] == "scripts/run/run_cac.py":
            (out / "cac__s0.json").write_text(json.dumps({"verified": [{"source": "llm", "depth": 4}]}))
        elif argv[0] == "scripts/run/run_compile.py":
            (out / "next_adapter.txt").write_text(str(out / "adapter"))
        elif argv[0] == "scripts/eval/judge_students.py":
            names = ["base"] + [a.split("=")[0] for a in argv[argv.index("--adapters") + 1:argv.index("--corpus")]]
            flags = [True, False, False, False]
            solved = {"base": [0, 0, 0, 0], "g1": [1, 0, 0, 0], "g2": [1, 1, 0, 0], "g3": [1, 1, 1, 0],
                      "frozen": [1, 0, 0, 0], "dreams": [0, 0, 0, 0]}
            (out / "judge.json").write_text(json.dumps({"covered": flags, "scores": {
                n: {"overall": sum(solved[n]) / 4, "reach": 1, "by_depth": {"1": 1.0}, "solved": solved[n]}
                for n in names}}))
        return 0

    def replay(self, out, cycles, seed, world_offset=0):
        self.replays.append(Path(out).name)
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / f"cac__s{seed}.json").write_text(json.dumps({"verified": [{"program": ["sort"], "depth": 2}]}))


def test_the_study_distils_dreams_judges_by_coverage_over_every_corpus_and_records_the_students_share(tmp_path):
    a = argparse.Namespace(model="Qwen/Qwen3-4B", preset="kaggle", seed=0, generations=3, first_cycles=20,
                           cycles=10, steps=200, tasks=12, k=8, depths=[1, 2], generation_min=80, reserve_min=150,
                           out=str(tmp_path / "st"), uncovered=10, judge_covered=4, pool=60, dreams=True)
    f = Fake()
    s = st.selfteach(a, run=f, replay=f.replay)
    dreams = next(c for c in f.calls if c[0].endswith("run_compile.py") and Path(c[-1]).name == "dreams")
    assert dreams[dreams.index("--corpus") + 1] == "dreams"
    assert [Path(p).parent.name for p in dreams[dreams.index("--run") + 1:dreams.index("--model")]] == \
        ["g1-replay", "g2-cac", "g3-cac"]                                # as large as the last generation's corpus
    judge = f.calls[-1]
    assert judge[judge.index("--uncovered") + 1] == "10" and judge[judge.index("--covered") + 1] == "4"
    corpora = [Path(p).parent.name for p in judge[judge.index("--corpus") + 1:judge.index("--uncovered")]]
    assert corpora == ["g1-replay", "g2-cac", "g3-cac", "g2-frozen", "g3-frozen"]   # every student's corpus
    names = [x.split("=")[0] for x in judge[judge.index("--adapters") + 1:judge.index("--corpus")]]
    assert names == ["g1", "g2", "g3", "frozen", "dreams"]
    v = s["verdict"]
    assert v["pass_uncovered"] and v["uncovered"]["g3"] == pytest.approx(2 / 3)
    assert s["generations"][1]["in_loop"]["student_run"]["llm"] == 1
    assert s["generations"][1]["in_loop"]["frozen_run"]["symbolic"] == 1


report_mod = _load("selfteach_report", "scripts/eval/selfteach_report.py")


def _seed_folder(root, name, l_unc, g1_unc, frozen_unc, dreams_unc):
    """A seed's judge with 20 uncovered tasks: each model solves the first n of them."""
    flags = [False] * 20 + [True] * 4
    sol = lambda n: [1] * n + [0] * (20 - n) + [1, 1, 1, 1]
    scores = {"base": sol(0), "g1": sol(g1_unc), "g2": sol((g1_unc + l_unc) // 2), "g3": sol(l_unc),
              "frozen": sol(frozen_unc), "dreams": sol(dreams_unc)}
    d = root / name
    (d / "judge").mkdir(parents=True)
    (d / "judge" / "judge.json").write_text(json.dumps({"covered": flags, "scores": {
        n: {"overall": sum(s) / len(s), "solved": s} for n, s in scores.items()}}))
    return d


def test_the_pooled_headline_needs_all_three_hypotheses_and_every_seed(tmp_path):
    seeds = [_seed_folder(tmp_path, f"s{i}", 12, 3, 4, 2) for i in range(3)]
    out, lines = report_mod.report(seeds, 3)
    assert out["headline"] and all(out["significant"].values())
    assert out["tests"]["H1 growth"]["wins"] == 27 and out["tests"]["H1 growth"]["losses"] == 0
    out, _ = report_mod.report(seeds[:2] + [tmp_path / "never-judged"], 3)
    assert not out["headline"] and out["missing"]                          # a missing seed fails it
    weak = [_seed_folder(tmp_path, f"w{i}", 5, 3, 5, 2) for i in range(3)]  # level with the frozen control
    out, _ = report_mod.report(weak, 3)
    assert not out["significant"]["H2 compounding"] and not out["headline"]


def test_the_generalisation_rungs_are_one_seed_each_and_fit_a_kaggle_session():
    from medha.compute import rung
    from medha.compute.runners.launch import LaunchPlan, _hours

    gpu_run = _load("gpu_run", "scripts/infra/gpu_run.py")
    for seed in (1, 2, 3):
        r = rung(f"selfteach5-s{seed}")
        (step,) = r.steps
        a = step.argv()
        assert step.out == f"results/selfteach/qwen3-4b-g5-s{seed}"
        assert a[a.index("--seed") + 1] == str(seed) and a[a.index("--generations") + 1] == "5"
        assert a[a.index("--uncovered") + 1] == "10" and "--dreams" in a
        fits, hours, _ = _hours(gpu_run.estimator(), LaunchPlan(r, "x", "src"), "kaggle-t4")
        assert fits and 6 < hours < 11.5                                    # under one 12 h session
    assert rung("selfteach").steps[0].out == "results/selfteach/qwen3-4b"   # the 12 Dec path is kept
