"""The external yardstick (BIG-bench list_functions): parsed from its task.json format, split the same way for every model,
and judged by the same sandboxed verifier as any Medha task."""

import json

from medha.compounding.benchmarks import list_function_tasks, load_list_functions
from medha.compounding.sandbox import Executor


def _write(tmp_path, name, pairs, as_strings=True, target_list=False):
    ex = []
    for x, y in pairs:
        tgt = str(y) if as_strings else y
        ex.append({"input": str(x) if as_strings else x, "target": [tgt] if target_list else tgt})
    (tmp_path / f"{name}.json").write_text(json.dumps({"name": name, "examples": ex}))


def test_task_json_is_parsed_including_target_lists_and_bad_rows(tmp_path):
    _write(tmp_path, "c001", [([3, 1, 2], [1, 2, 3]), ([5, 4], [4, 5])])
    _write(tmp_path, "c002", [([1], [1, 1])], target_list=True)
    (tmp_path / "c003.json").write_text(json.dumps({"examples": [{"input": "not a list", "target": "[1]"}]}))
    fns = load_list_functions(tmp_path)
    assert fns["c001"] == [([3, 1, 2], [1, 2, 3]), ([5, 4], [4, 5])]
    assert fns["c002"] == [([1], [1, 1])] and "c003" not in fns


def test_every_model_gets_the_same_split_and_short_functions_are_skipped(tmp_path):
    pairs = [([i, i + 1], [i + 1, i]) for i in range(20)]
    _write(tmp_path, "c010", pairs)
    _write(tmp_path, "c011", pairs[:5])                                 # fewer than shown + 2
    fns = load_list_functions(tmp_path)
    a, b = list_function_tasks(fns, shown=4), list_function_tasks(fns, shown=4)
    assert [t.uid for t in a] == ["c010"]
    assert a[0].examples == b[0].examples and a[0].tests == b[0].tests
    assert len(a[0].examples) == 4 and len(a[0].tests) == 16
    assert not set(map(str, a[0].examples)) & set(map(str, a[0].tests))


def test_a_correct_solve_passes_the_hidden_pairs_and_a_wrong_one_does_not(tmp_path):
    _write(tmp_path, "c020", [([i, i + 1, i + 2], [i + 2, i + 1, i]) for i in range(12)])
    (t,) = list_function_tasks(load_list_functions(tmp_path))
    ex = Executor()
    assert ex.verify("def solve(xs):\n    return xs[::-1]\n", t.examples + t.tests).ok
    assert not ex.verify("def solve(xs):\n    return sorted(xs)\n", t.examples + t.tests).ok


def test_the_yardstick_rung_measures_every_base_on_its_placement():
    import importlib.util
    from pathlib import Path

    from medha.compute import rung
    from medha.compute.runners.launch import LaunchPlan, _hours

    spec = importlib.util.spec_from_file_location("gpu_run", Path(__file__).resolve().parents[1] / "scripts/infra/gpu_run.py")
    gpu_run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gpu_run)
    r = rung("listfn-bases")
    assert [s.model for s in r.steps] == ["qwen3-4b", "qwen3-14b", "qwen25-coder-14b", "phi4-14b"]
    a = r.steps[0].argv()
    assert a[1] == "scripts/eval/bench_listfn.py" and a[a.index("--engine") + 1] == "vllm"
    fits, hours, _ = _hours(gpu_run.estimator(), LaunchPlan(r, "x", "src"), "kaggle-t4")
    assert fits and hours < 11.5
