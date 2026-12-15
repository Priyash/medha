"""scripts/analysis/selfplay_logs.py: analyses A1-A4 on synthetic run folders built to hit each threshold both ways."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("selfplay_logs", ROOT / "scripts/analysis/selfplay_logs.py")
sl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sl)


def write(folder, rollouts=(), proposals=()):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "rollouts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rollouts))
    (folder / "proposals.jsonl").write_text("".join(json.dumps(r) + "\n" for r in proposals))
    return folder


def run_rows(flat_by_round, per_update=10, updates=4, entropy=lambda u: 0.1, informative=1, kind="world"):
    """10 rounds (logged 0-9) x `updates` updates x `per_update` groups; `flat_by_round(n)` is the flat share of plan round n
    (1-10). A flat group is all-zero; an informative one has `informative` successes out of 4 and four different answers."""
    rows, u = [], 0
    for r0 in range(10):
        for _ in range(updates):
            u += 1
            n_flat = round(flat_by_round(r0 + 1) * per_update)
            for g in range(per_update):
                flat = g < n_flat
                rows.append({"u": u, "round": r0, "kind": kind, "task": f"w{u}-{g}", "depth": 3,
                             "rewards": [0.0] * 4 if flat else [1.0] * informative + [0.0] * (4 - informative),
                             "answers": ["x"] * 4 if flat else ["a b", "c d", "e f", "g h"]})
            rows.append({"u": u, "step": {"entropy": entropy(u), "nonfinite": False, "groups": per_update - n_flat,
                                          "skipped": n_flat}})
    return rows


# ------------------------------------------------------------------ A1
@pytest.mark.parametrize("late,starved", [(0.8, True), (0.7, True), (0.6, False), (0.0, False)])
def test_a1_starved_at_a_flat_share_of_070_or_more_in_rounds_6_to_10(tmp_path, late, starved):
    d = write(tmp_path / "r", run_rows(lambda n: 0.9 if n <= 5 else late))          # rounds 1-5 are flat; only 6-10 count
    res = sl.analyse(d, boot=20)
    assert res["a1"]["flat_share_late"] == pytest.approx(late) and res["a1"]["starved"] is starved
    text = "\n".join(sl.report(res))
    line = next(x for x in text.splitlines() if x.startswith("A1 verdict"))
    assert ("starved" in line) is starved                    # the word appears in the verdict line exactly when it applies
    assert "starved" not in "\n".join(x for x in text.splitlines() if not x.startswith("A1 verdict")) or starved


def test_a1_uses_one_based_rounds_and_needs_data_in_rounds_6_to_10(tmp_path):
    res = sl.analyse(write(tmp_path / "a", run_rows(lambda n: 0.5)), boot=5)
    assert sorted(res["a1"]["rounds"]) == list(range(1, 11))               # logged 0-9 are the plan's rounds 1-10
    short = [r for r in run_rows(lambda n: 0.9) if r.get("round", 0) <= 3]  # a run that stopped after 4 rounds
    res = sl.analyse(write(tmp_path / "b", short), boot=5)
    assert res["a1"]["flat_share_late"] is None and not res["a1"]["starved"]
    assert "insufficient data" in "\n".join(sl.report(res))


def test_a1_splits_flat_groups_and_flags_collapse_when_identical_answers_are_half_of_the_all_one_flats(tmp_path):
    def rows(identical):
        out = [{"u": 1, "round": 6, "kind": "world", "task": f"t{i}", "depth": 2, "rewards": [1.0] * 4,
                "answers": ["same"] * 4 if i < identical else ["s1", "s2", "s3", "s4"]} for i in range(10)]
        out += [{"u": 1, "round": 6, "kind": "world", "task": "z", "depth": 2, "rewards": [0.0] * 4, "answers": ["q"] * 4},
                {"u": 1, "round": 6, "kind": "world", "task": "p", "depth": 2, "rewards": [0.5] * 4, "answers": ["q"] * 4}]
        return out
    hi = sl.analyse(write(tmp_path / "hi", rows(5)), boot=5)["a1"]            # 5 of 10 = 0.5: collapse
    lo = sl.analyse(write(tmp_path / "lo", rows(4)), boot=5)["a1"]            # 0.4
    c = hi["rounds"][7]
    assert (c["all_one"], c["all_zero"], c["partial"], c["identical_one"]) == (10, 1, 1, 5)
    assert hi["collapse"] and not lo["collapse"] and hi["identical_share_of_all_one"] == pytest.approx(0.5)


def test_a1_slope_follows_the_trend_and_its_interval_holds_zero_when_there_is_none(tmp_path):
    rising = sl.analyse(write(tmp_path / "up", run_rows(lambda n: 0.05 * n)), boot=100)["a1"]
    assert rising["slope"] == pytest.approx(0.05) and rising["slope_ci"][0] > 0
    flat = sl.analyse(write(tmp_path / "fl", run_rows(lambda n: 0.4)), boot=100)["a1"]
    assert flat["slope"] == 0 and flat["slope_ci"][0] <= 0 <= flat["slope_ci"][1]


def test_a1_informative_groups_per_update_against_the_other_arm(tmp_path):
    other = write(tmp_path / "world", run_rows(lambda n: 0.5))                  # 5 informative groups an update
    same = sl.analyse(write(tmp_path / "a1", run_rows(lambda n: 0.5)), versus=other, boot=5)
    more = sl.analyse(write(tmp_path / "a2", run_rows(lambda n: 0.375)), versus=other, boot=5)   # 6.25 -> rounds to 6 flat=4
    assert same["versus"]["ratio"] == pytest.approx(1.0) and same["versus"]["mechanism_null"]
    assert more["versus"]["ratio"] == pytest.approx(1.2) and more["versus"]["mechanism_null"]       # 6 / 5: below 1.25
    top = sl.analyse(write(tmp_path / "a3", run_rows(lambda n: 0.3)), versus=other, boot=5)          # 7 / 5 = 1.4
    assert top["versus"]["ratio"] == pytest.approx(1.4) and not top["versus"]["mechanism_null"]
    assert "H2 null expected by mechanism" in "\n".join(sl.report(same))
    assert "H2 null expected" not in "\n".join(sl.report(top))


def test_a1_entropy_first_and_last_five_nonfinite_and_skipped(tmp_path):
    rows = run_rows(lambda n: 0.5, updates=2, entropy=lambda u: 0.10 if u <= 5 else 0.04)
    for r in rows:
        if r.get("step") and r["u"] in (3, 9):
            r["step"]["nonfinite"] = True
    a = sl.analyse(write(tmp_path / "e", rows), boot=5)["a1"]
    assert a["entropy_first5"] == pytest.approx(0.10) and a["entropy_last5"] == pytest.approx(0.04)
    assert a["nonfinite"] == 2 and a["skipped"] == 20 * 5 and a["updates"] == 20


# ------------------------------------------------------------------ A2
def test_a2_matches_a_hand_computed_group_and_is_descriptive_only(tmp_path):
    g = {"u": 1, "round": 0, "kind": "world", "task": "t", "depth": 1, "rewards": [1.0, 0.0],
         "answers": ["a b c d e f", "a b X Y Z W"]}
    res = sl.analyse(write(tmp_path / "r", [g]), boot=5)["a2"]
    # mean .5, A = (+.5, -.5); the failed answer departs at token 2 of 6: tail = .5 * (6 - 2) / (.5 * 6); N = 3 / 6
    assert res["tail"] == pytest.approx(2 / 3) and res["negative_share"] == pytest.approx(0.5)
    assert res["control"] == pytest.approx(0.5, abs=0.06) and res["groups"] == 1 and res["failed_answers"] == 1
    assert res["descriptive_thresholds"] == {"tail>=0.40": True, "N>=0.55": False, "tail-control>=0.05": True}
    text = "\n".join(sl.report(sl.analyse(write(tmp_path / "s", [g]), boot=5)))
    assert "DESCRIPTIVE ONLY" in text and "gates nothing" in text and "E3" not in text.split("## A2")[1].split("## A3")[0]


def test_a2_edges_first_token_differs_prefix_answer_and_flat_groups(tmp_path):
    base = {"u": 1, "round": 0, "kind": "world", "depth": 1, "rewards": [1.0, 0.0]}
    first = sl.a2([dict(base, task="a", answers=["a b c", "X b c"])])
    assert first["tail"] == pytest.approx(1.0)                               # differs at token 0: the whole answer is tail
    prefix = sl.a2([dict(base, task="b", answers=["a b c d", "a b"])])
    assert prefix["tail"] == pytest.approx(0.0)                              # a prefix of the best never departs from it
    flat = sl.a2([dict(base, task="c", rewards=[0.0, 0.0], answers=["a", "b"])])
    assert flat["tail"] is None and flat["groups"] == 0                      # flat groups carry no advantage


# ------------------------------------------------------------------ A3
def props(per_round, asked=20):
    """per_round(n) -> (valid, new, learnable, fresh_fp_count); fingerprints are unique per (round, k) unless reused."""
    rows, nxt = [], 0
    for r0 in range(10):
        valid, new, learn, fresh = per_round(r0 + 1)
        for i in range(asked):
            row = {"round": r0, "valid": i < valid}
            if i < valid:
                if i < fresh:
                    nxt += 1
                    fp = f"f{nxt}"
                else:
                    fp = "f1"                                                   # a fingerprint seen before
                row.update(fp=fp, new=i < new)
                if i < new and i < learn:
                    row.update(rate=0.3, learnable=True)
            rows.append(row)
    return rows


def a3_of(tmp_path, name, per_round, asked=20):
    return sl.analyse(write(tmp_path / name, [{"u": 1, "round": 0, "kind": "world", "task": "t", "depth": 1,
                                                "rewards": [1.0, 0.0], "answers": ["a", "b"]}], props(per_round, asked)),
                      boot=5)["a3"]


def test_a3_healthy_supply_is_not_bounded(tmp_path):
    a = a3_of(tmp_path, "ok", lambda n: (15, 12, 4, 6))
    assert not a["supply_bounded"] and not a["proposer_bottleneck"]
    assert a["rounds"][3]["valid_share"] == 0.75 and a["rounds"][3]["learnable_new"] == 4
    assert a["rounds"][10]["fp_cumulative"] == 60 and a["rounds"][1]["fp_new"] == 6    # 6 fresh fingerprints x 10 rounds


def test_a3_duplicates_at_060_of_the_valid_ones_bound_the_supply(tmp_path):
    assert a3_of(tmp_path, "d1", lambda n: (15, 5, 4, 6))["conditions"]["dup>=0.6"]            # 10 / 15 = 0.67
    assert not a3_of(tmp_path, "d2", lambda n: (15, 7, 4, 6))["conditions"]["dup>=0.6"]        # 8 / 15 = 0.53


def test_a3_learnable_new_below_3_in_5_rounds_bounds_the_supply(tmp_path):
    five = a3_of(tmp_path, "l5", lambda n: (15, 12, 2 if n <= 5 else 4, 6))
    four = a3_of(tmp_path, "l4", lambda n: (15, 12, 2 if n <= 4 else 4, 6))
    assert five["conditions"]["learnable-new<3 in >=5 rounds"] and five["rounds_below_3_learnable"] == 5
    assert not four["conditions"]["learnable-new<3 in >=5 rounds"] and four["rounds_below_3_learnable"] == 4


def test_a3_fingerprint_increments_below_half_in_the_late_rounds_bound_the_supply(tmp_path):
    cond = "fp increments 6-10 < half of 1-5"
    assert a3_of(tmp_path, "f0", lambda n: (15, 12, 4, 6 if n <= 5 else 0))["conditions"][cond]        # 0 < 15
    assert a3_of(tmp_path, "f1", lambda n: (15, 12, 4, 6 if n <= 5 else 2))["conditions"][cond]        # 10 < 15
    assert not a3_of(tmp_path, "f2", lambda n: (15, 12, 4, 6 if n <= 5 else 3))["conditions"][cond]    # 15 is not < 15
    assert not a3_of(tmp_path, "f3", lambda n: (15, 12, 4, 6))["conditions"][cond]


def test_a3_proposer_is_the_bottleneck_below_a_valid_share_of_030(tmp_path):
    low = a3_of(tmp_path, "v5", lambda n: (5, 4, 3, 3))                      # 5 / 20 = 0.25
    edge = a3_of(tmp_path, "v6", lambda n: (6, 5, 3, 3))                     # 6 / 20 = 0.30: not below
    assert low["proposer_bottleneck"] and not edge["proposer_bottleneck"]
    assert "proposer is the bottleneck" in "\n".join(sl.report(sl.analyse(
        write(tmp_path / "v5r", [{"u": 1, "round": 0, "kind": "world", "task": "t", "depth": 1, "rewards": [1.0, 0.0],
                                   "answers": ["a", "b"]}], props(lambda n: (5, 4, 3, 3))), boot=5)))


# ------------------------------------------------------------------ A4
def reward_rows(first_slope, revisit_slope):
    """World tasks seen once (first visits) with a mean reward changing by `first_slope` a round, and proposed tasks seen
    again later with a mean reward changing by `revisit_slope` a round."""
    rows, u = [], 0
    for r0 in range(10):
        u += 1
        rows.append({"u": u, "round": r0, "kind": "world", "task": f"w{r0}", "depth": 2, "answers": ["a", "b"],
                     "rewards": [0.5 + first_slope * r0] * 2})
        rows.append({"u": u, "round": r0, "kind": "proposed-first" if r0 == 0 else "proposed", "task": "p1", "depth": 2,
                     "answers": ["a", "b"], "rewards": [0.2 + revisit_slope * r0] * 2})
    return rows


def test_a4_recall_is_a_flat_or_falling_first_visit_reward_with_a_rising_revisit_reward(tmp_path):
    recall = sl.analyse(write(tmp_path / "rec", reward_rows(-0.01, 0.03)), boot=5)["a4"]
    assert recall["recall"] and recall["first_visit_slope"] == pytest.approx(-0.01)
    assert recall["revisit_slope"] == pytest.approx(0.03)
    learning = sl.analyse(write(tmp_path / "lrn", reward_rows(0.02, 0.03)), boot=5)["a4"]
    assert not learning["recall"]
    both_flat = sl.analyse(write(tmp_path / "fl", reward_rows(0.0, 0.0)), boot=5)["a4"]
    assert not both_flat["recall"]                                           # revisits must actually rise


def rejudge_verdict(ci, discordance=0.06, win_share=0.62):
    return {"parts": {"external": {"pass_rate": {"grpo-anchored:base": {"ci": ci, "discordance": discordance,
                                                                       "win_share": win_share}}}}}


def test_a4_no_transfer_needs_rising_reward_and_a_list_functions_interval_holding_zero(tmp_path):
    rows = reward_rows(0.02, 0.0)
    d = write(tmp_path / "r", rows)
    holds = sl.analyse(d, rejudge=rejudge_verdict([-0.004, 0.011]), boot=5)["a4"]
    excl = sl.analyse(d, rejudge=rejudge_verdict([0.004, 0.02]), boot=5)["a4"]
    none = sl.analyse(d, boot=5)["a4"]
    assert holds["no_transfer"] is True and excl["no_transfer"] is False and none["no_transfer"] is None
    flat = sl.analyse(write(tmp_path / "f", reward_rows(0.0, 0.0)), rejudge=rejudge_verdict([-0.004, 0.011]), boot=5)["a4"]
    assert flat["no_transfer"] is False                                      # reward did not go up: nothing to explain
    r = holds["realised"]["grpo-anchored:base"]
    assert r["discordance"] == 0.06 and r["win_share"] == 0.62 and r["design"] == [0.10, 0.70]
    text = "\n".join(sl.report(sl.analyse(d, rejudge=rejudge_verdict([-0.004, 0.011]), boot=5)))
    assert "no transfer" in text and "discordance 0.060 and win share 0.62 against the design 0.10 / 0.70" in text


# ------------------------------------------------------------------ the command line
def test_the_command_writes_the_report_and_json_and_prints_the_verdict(tmp_path):
    d = write(tmp_path / "run", run_rows(lambda n: 0.9), proposals=props(lambda n: (15, 12, 4, 6)))
    r = subprocess.run([sys.executable, str(ROOT / "scripts/analysis/selfplay_logs.py"), str(d), "--bootstrap", "20",
                        "--out", str(tmp_path / "o")], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    assert "A1 verdict: starved" in r.stdout and (tmp_path / "o" / "report.md").exists()
    res = json.loads((tmp_path / "o" / "selfplay_logs.json").read_text())
    assert res["a1"]["starved"] and set(res) >= {"a1", "a2", "a3", "a4"}
    empty = subprocess.run([sys.executable, str(ROOT / "scripts/analysis/selfplay_logs.py"), str(tmp_path / "nope"),
                            "--out", str(tmp_path / "o2")], cwd=ROOT, capture_output=True, text=True)
    assert empty.returncode != 0 and "no rollouts.jsonl" in empty.stderr
