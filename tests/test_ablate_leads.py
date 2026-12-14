"""The four-lead study (scripts/run/ablate_leads.py, scripts/eval/ablate_report.py): each arm changes exactly its switch,
the policy switch really keeps the policy uniform, runs write their metrics, and the report's statistics
(paired differences, bootstrap CI, sign-flip p, Holm, the amplification compute control) say what they should."""

import dataclasses
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, next((ROOT / "scripts").glob(f"*/{name}.py")))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


al, ar = load("ablate_leads"), load("ablate_report")


def test_each_arm_changes_only_its_switch():
    ref = dataclasses.asdict(al.config("reference", 40))
    assert ref["symbolic_mining"] and ref["search_learn"] and ref["search_wake_mult"] == 2
    assert ref["search_window"] == 0 and ref["grammar"] == "growing" and ref["irreducible"] and ref["cycles"] == 40
    for arm, change in al.ARMS.items():
        got = dataclasses.asdict(al.config(arm, 40))
        diff = {k for k in ref if ref[k] != got[k]}
        assert diff == set(change), (arm, diff)


def test_a_run_writes_its_metrics_and_the_policy_switch_keeps_the_policy_uniform(tmp_path):
    import random

    from medha.compounding.backends import NullBackend
    from medha.compounding.loop import CACRun

    small = dict(train_per_cycle=6, validation_per_cycle=2, sealed_per_cycle=2, frontier_probe=0)
    runs = {}
    for arm in ("reference", "no-policy"):
        random.seed(0)
        run = CACRun(dataclasses.replace(al.config(arm, 3), **small), "cac", 0, tmp_path / arm, backend=NullBackend())
        rec = run.run(log=lambda *_: None)
        runs[arm] = run
        m = al.metrics(rec, 1.0)
        assert m["cycles"] == 3 and len(m["reach"]) == 3 and m["late_reach"] == sum(m["reach"]) / 3
    counts = lambda r: sum(sum(c.values()) for c in getattr(r.channel.policy, "counts", {}).values())  # noqa: E731
    assert len(runs["reference"].channel.certified) > 0 and counts(runs["reference"]) > 0   # refit on its programs
    assert len(runs["no-policy"].channel.certified) > 0 and counts(runs["no-policy"]) == 0  # never refit: uniform


def arms_with(effects: dict[str, float], n: int = 12):
    """Synthetic paired runs: late reach = seed noise + the arm's effect."""
    import random

    rng = random.Random(0)
    noise = [rng.gauss(0, 0.3) for _ in range(n)]
    return {arm: {s: {"arm": arm, "seed": s, "late_reach": 5 + e + noise[s] + rng.gauss(0, 0.1),
                      "auc_reach": 4 + e, "late_sealed": 0.5, "max_reach": 7}
                  for s in range(n)} for arm, e in effects.items()}


def test_the_report_finds_real_effects_and_not_null_ones():
    arms = arms_with({"reference": 0, "no-knowledge": -2.0, "no-policy": -1.5, "no-amplification": -1.0,
                      "amp-2x-budget": -0.6, "recency": 0.0, "none": -3})
    v = ar.verdicts(arms)
    for lead in ("knowledge", "policy", "amplification"):
        assert v[lead]["verdict"] == "SIGNIFICANT" and v[lead]["ci"][0] > 0 and v[lead]["p_holm"] < 0.05, lead
    assert v["recency"]["verdict"] == "not significant"
    assert v["controls"]["all three (reference - none)"]["mean"] > 2.5


def test_amplification_must_also_beat_twice_the_budget_everywhere():
    arms = arms_with({"reference": 0, "no-knowledge": -2, "no-policy": -2, "no-amplification": -1.0,
                      "amp-2x-budget": 0.3, "recency": 0, "none": -3})
    assert ar.verdicts(arms)["amplification"]["verdict"].startswith("not significant (does not beat 2x budget")


def _confirm_arms(effect, evals_ratio=1.0, n=60, start=60):
    arms = arms_with({"reference": 0, "amp-matched-budget": -effect}, n=n)
    return {arm: {s + start: {**m, "seed": s + start, "search_evals": 1e6 * (evals_ratio if arm != "reference" else 1)}
                  for s, m in runs.items()} for arm, runs in arms.items()}


def test_the_confirmation_needs_a_real_effect_at_matched_evaluations():
    c = ar.confirm(_confirm_arms(1.0))
    assert c["verdict"] == "CONFIRMED" and c["ci"][0] > 0 and c["p"] < 0.05 and c["seeds"] == [60, 119]
    assert ar.confirm(_confirm_arms(0.0))["verdict"] == "not confirmed"
    assert ar.confirm(_confirm_arms(-1.0))["verdict"] == "not confirmed"          # the wrong direction never confirms
    assert ar.confirm(_confirm_arms(1.0, evals_ratio=1.1))["verdict"].startswith("void (evaluations differ by +10.0%")
    assert ar.confirm(_confirm_arms(1.0, evals_ratio=1.04))["verdict"] == "CONFIRMED"   # within 5%
    assert ar.confirm({"reference": {}})["verdict"] == "not run"


def test_the_report_script_writes_the_confirmation(tmp_path):
    for arm, runs in _confirm_arms(1.0, n=12).items():
        (tmp_path / arm).mkdir()
        for s, m in runs.items():
            (tmp_path / arm / f"s{s}.json").write_text(json.dumps(m))
    import subprocess
    import sys

    r = subprocess.run([sys.executable, str(ROOT / "scripts/eval/ablate_report.py"), str(tmp_path), "--out",
                        str(tmp_path / "report"), "--confirm"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    text = (tmp_path / "report" / "report.md").read_text()
    assert "| reference - amp-matched-budget (late reach) | 12 | 60-71 |" in text and "**CONFIRMED**" in text
    assert json.loads((tmp_path / "report" / "verdicts.json").read_text())["verdict"] == "CONFIRMED"


def test_statistics():
    assert ar.sign_flip_p([1.0] * 10) == 2 / 2 ** 10                 # exact: only all-plus and all-minus
    assert ar.sign_flip_p([1, -1, 1, -1]) == 1.0
    lo, hi = ar.bootstrap_ci([1.0, 2.0, 3.0, 4.0])
    assert 1.0 <= lo < 2.5 < hi <= 4.0
    assert ar.holm({"a": 0.01, "b": 0.04, "c": 0.03}) == {"a": 0.03, "c": 0.06, "b": 0.06}


def test_the_report_script_writes_a_table_and_verdicts(tmp_path):
    for arm, runs in arms_with({a: 0 for a in al.ARMS}, n=3).items():
        (tmp_path / arm).mkdir()
        for s, m in runs.items():
            (tmp_path / arm / f"s{s}.json").write_text(json.dumps({**m, "search_evals": 10, "unbounded_so_far": False}))
    import subprocess
    import sys

    r = subprocess.run([sys.executable, str(ROOT / "scripts/eval/ablate_report.py"), str(tmp_path), "--out",
                        str(tmp_path / "report")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "| knowledge |" in (tmp_path / "report" / "report.md").read_text()
    assert json.loads((tmp_path / "report" / "verdicts.json").read_text())["knowledge"]["n"] == 3


def test_the_model_level_replay_uses_the_same_switches_and_the_same_world(tmp_path):
    from medha.compounding.expert import final_world, replay_record, task_fingerprint
    from medha.compounding.leads import ARMS, lead_config

    assert set(ARMS) == set(al.ARMS) and lead_config("no-knowledge", 3).symbolic_mining is False
    a = replay_record(tmp_path / "ref", cycles=2, seed=0)
    b = replay_record(tmp_path / "nok", cycles=2, seed=0, arm="no-knowledge")
    assert b["config"]["symbolic_mining"] is False and a["config"]["symbolic_mining"] is True
    tasks = lambda r: final_world(r).batch([1, 2, 3, 4])  # noqa: E731
    assert task_fingerprint(tasks(a)) == task_fingerprint(tasks(b))     # one world: the same judge tasks
