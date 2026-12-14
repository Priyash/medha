"""scripts/eval/student_report.py: the model-level verdicts (lead-students, selfteach) from the GPU runs' JSON."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("student_report", ROOT / "scripts" / "eval" / "student_report.py")
sr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sr)

N = 96


def _score(solved):
    return {"overall": sum(solved) / len(solved), "by_depth": {str(d): 0.5 for d in range(1, 9)}, "solved": solved}


def _lead_reports(tmp_path, solved: dict, prints=None):
    base = [i < 10 for i in range(N)]
    for arm, s in solved.items():
        d = tmp_path / f"qwen3-4b-experience-{arm}"
        d.mkdir()
        r = {"tasks_fingerprint": (prints or {}).get(arm, "fp"), "base": _score(base), "student": _score(s),
             "split": {"student": {"covered": 0.7, "uncovered": 0.3}, "base": {"covered": 0.2, "uncovered": 0.0}}}
        (d / "report.json").write_text(json.dumps(r))


def test_exact_sign_test():
    assert sr.sign_test([1] * 10, [0] * 10) == {"wins": 10, "losses": 0, "p": 2 / 2 ** 10}
    assert sr.sign_test([1, 0], [0, 1])["p"] == 1.0
    assert sr.sign_test([1, 1], [1, 1]) == {"wins": 0, "losses": 0, "p": 1.0}       # ties carry no information
    with pytest.raises(ValueError):
        sr.sign_test([1], [1, 0])


def test_lead_verdicts_follow_the_preregistered_rule(tmp_path):
    ref = [i < 60 for i in range(N)]
    _lead_reports(tmp_path, {
        "reference": ref,
        "no-knowledge": [i < 30 for i in range(N)],                    # 30 wins, 0 losses
        "no-policy": ref,                                              # identical: no evidence
        "no-amplification": [i < 55 or 60 <= i < 63 for i in range(N)],   # 5 wins, 3 losses
        "recency": [i < 50 for i in range(N)],                         # the wrong direction
    })
    out, lines = sr.leads(tmp_path)
    v = out["leads"]
    assert v["knowledge"]["verdict"] == "SIGNIFICANT" and (v["knowledge"]["wins"], v["knowledge"]["losses"]) == (30, 0)
    assert v["policy"]["verdict"] == "not significant" and v["policy"]["p"] == 1.0
    assert v["amplification"]["verdict"] == "not significant" and v["amplification"]["wins"] == 5
    assert v["recency"]["verdict"] == "not significant" and (v["recency"]["wins"], v["recency"]["losses"]) == (0, 10)
    assert v["knowledge"]["p_holm"] >= v["knowledge"]["p"]
    assert any(line.startswith("| knowledge | reference - no-knowledge | 30/0 |") for line in lines)


def test_students_judged_on_different_tasks_are_refused(tmp_path):
    _lead_reports(tmp_path, {"reference": [True] * N, "no-knowledge": [False] * N},
                  prints={"reference": "a", "no-knowledge": "b"})
    with pytest.raises(SystemExit, match="different tasks"):
        sr.leads(tmp_path)


def _selfteach(tmp_path, overall: dict):
    scores = {}
    for name, share in overall.items():
        solved = [i < round(share * 120) for i in range(120)]
        scores[name] = {**_score(solved), "reach": 3}
    (tmp_path / "judge").mkdir()
    (tmp_path / "judge" / "judge.json").write_text(json.dumps({"tasks": 120, "k": 8, "scores": scores}))
    (tmp_path / "summary.json").write_text(json.dumps({"stopped": None, "generations_done": 3}))


def test_selfteach_pass_needs_growth_and_compounding(tmp_path):
    _selfteach(tmp_path, {"base": 0.1, "g1": 0.4, "g2": 0.45, "g3": 0.5, "frozen": 0.4})
    out, lines = sr.selfteach(tmp_path)
    assert out["verdict"]["pass"] and out["generations"] == ["g1", "g2", "g3"]
    assert out["sign_tests"]["g3 - g1"]["wins"] == 12 and out["sign_tests"]["g3 - frozen"]["p"] < 0.05
    assert "- verdict: **PASS**" in "\n".join(lines) and out["summary"]["generations_done"] == 3


@pytest.mark.parametrize("g3,frozen,growth,compounding", [(0.44, 0.3, False, True), (0.5, 0.47, True, False)])
def test_selfteach_fails_without_either(tmp_path, g3, frozen, growth, compounding):
    _selfteach(tmp_path, {"base": 0.1, "g1": 0.4, "g3": g3, "frozen": frozen})
    v = sr.selfteach(tmp_path)[0]["verdict"]
    assert (v["growth"], v["compounding"], v["pass"]) == (growth, compounding, False)


def test_selfteach_without_a_judge_says_so(tmp_path):
    with pytest.raises(SystemExit, match="did not reach its judge"):
        sr.selfteach(tmp_path)


def test_the_script_writes_report_and_verdicts(tmp_path):
    _selfteach(tmp_path, {"base": 0.1, "g1": 0.4, "g3": 0.5, "frozen": 0.3})
    r = subprocess.run([sys.executable, str(ROOT / "scripts/eval/student_report.py"), "selfteach", str(tmp_path), "--out",
                        str(tmp_path / "rep")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert json.loads((tmp_path / "rep" / "verdicts.json").read_text())["verdict"]["pass"] is True
    assert "| g3 - frozen |" in (tmp_path / "rep" / "report.md").read_text()
