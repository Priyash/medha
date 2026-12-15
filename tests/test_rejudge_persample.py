"""scripts/eval/rejudge_persample.py: the per-sample re-judge. Statistics on fixtures, sampling with a scripted backend, and
one end-to-end run (judge, then compare) on a tiny model."""

import importlib.util
import json
import subprocess
import sys
from math import comb
from pathlib import Path

import pytest

from medha.compounding.backends import Completion, LLMBackend
from medha.compounding.dsl import Task
from medha.compounding.sandbox import Executor
from medha.compounding.solver import Solver

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rejudge", ROOT / "scripts/eval/rejudge_persample.py")
rj = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rj)

REV = "```python\ndef solve(xs):\n    return xs[::-1]\n```"
SORT = "```python\ndef solve(xs):\n    return sorted(xs)\n```"
JUNK = "I am not sure."


class Cycle(LLMBackend):
    """Answers cycle through a fixed list: n samples hold exactly the first n of the cycle."""
    name = "cycle"

    def __init__(self, answers):
        self.answers = answers

    def generate(self, prompt, n, max_tokens, temperature):
        return [Completion(self.answers[i % len(self.answers)], 10, 10) for i in range(n)]


def test_pass_at_is_the_unbiased_estimator():
    assert rj.pass_at(0, 16, 4) == 0.0 and rj.pass_at(16, 16, 4) == 1.0
    assert rj.pass_at(1, 16, 4) == pytest.approx(0.25)                    # j / n for one pass
    assert rj.pass_at(3, 16, 4) == pytest.approx(1 - comb(13, 4) / comb(16, 4))
    assert rj.pass_at(13, 16, 4) == 1.0                                    # fewer than j failures: always a hit
    with pytest.raises(ValueError):
        rj.pass_at(5, 4, 1)


def test_every_sample_is_verified_not_only_up_to_the_first_pass():
    t = Task("t", (), [([1, 2], [2, 1]), ([3, 4], [4, 3])], [([5, 6], [6, 5]), ([1, 1], [1, 1])])
    solver = Solver(Cycle([REV, SORT, JUNK]), Executor(), samples=6, max_tokens=8)
    assert rj.pass_counts(solver, [t, t], 6, workers=2) == [2, 2]          # 2 of 6 are the reversal; none stopped early
    assert rj.pass_counts(solver, [t], 3) == [1]


def _file(seed, k, runs):
    return {"k": k, "seed": seed, "runs": runs}


def _runs(names, base, extra, part="external"):
    return {"base": {part: {"names": names, "counts": base}}, "grpo-anchored": {part: {"names": names, "counts": extra}},
            "grpo-world-v2": {part: {"names": names, "counts": base}}}


def test_seeds_are_averaged_per_task_so_they_never_count_as_extra_tasks():
    names = [f"c{i:03d}" for i in range(40)]
    base = [0] * 30 + [8] * 10
    better = [2] * 20 + [0] * 10 + [8] * 10                                # +2 of 16 on twenty functions
    files = [_file(s, 16, _runs(names, base, better)) for s in (1, 2, 3)]
    v = rj.compare(files, list(rj.DEFAULT_CONTRASTS))
    t = v["parts"]["external"]["pass_rate"]["grpo-anchored:grpo-world-v2"]
    assert t["n"] == 40 and t["wins"] == 20 and t["losses"] == 0 and t["ties"] == 20     # 40 functions, not 120 pairs
    assert t["mean"] == pytest.approx(20 * (2 / 16) / 40) and t["p"] < 0.01 and t["p_holm"] <= 2 * t["p"] + 1e-12
    assert t["ci"][0] > 0 and t["mean_a"] > t["mean_b"]
    assert t["discordant"] == 20 and t["discordance"] == 0.5 and t["win_share"] == 1.0   # what sign_test_power needs
    nothing = v["parts"]["external"]["pass_rate"]["grpo-anchored:base"]              # world-v2 == base here, anchored better
    assert nothing["p"] < 0.01
    same = rj.compare(files, ["grpo-world-v2:base"])["parts"]["external"]["pass_rate"]["grpo-world-v2:base"]
    assert same["p"] == 1.0 and same["wins"] == 0 and same["mean"] == 0.0            # identical runs: no signal
    assert same["discordant"] == 0 and same["discordance"] == 0.0 and same["win_share"] is None
    mixed = [_file(1, 16, _runs(names, [4] * 40, [5] * 10 + [3] * 5 + [4] * 25))]     # 10 up, 5 down, 25 unchanged
    m = rj.compare(mixed, ["grpo-anchored:base"])["parts"]["external"]["pass_rate"]["grpo-anchored:base"]
    assert (m["wins"], m["losses"], m["ties"], m["discordant"]) == (10, 5, 25, 15)
    assert m["discordance"] == pytest.approx(15 / 40) and m["win_share"] == pytest.approx(10 / 15)
    assert "pass@4" in v["parts"]["external"]


def test_world_tasks_of_different_seeds_are_separate_units_and_k_must_match():
    f1 = _file(1, 16, _runs(["a0", "a1", "a2"], [0, 0, 0], [8, 8, 8], part="heldout"))
    f2 = _file(2, 16, _runs(["b0", "b1", "b2"], [0, 0, 0], [8, 8, 8], part="heldout"))
    v = rj.compare([f1, f2], ["grpo-anchored:base"])
    assert v["parts"]["heldout"]["pass_rate"]["grpo-anchored:base"]["n"] == 6          # own tasks per seed: pooled
    f3 = _file(3, 8, _runs(["a0"], [0], [1]))
    with pytest.raises(ValueError, match="different k"):
        rj.compare([f1, f3], ["grpo-anchored:base"])
    dup = _file(1, 16, _runs(["x", "x"], [0, 0], [1, 1]))
    with pytest.raises(ValueError, match="duplicate"):
        rj.compare([dup], ["grpo-anchored:base"])


def test_the_per_sample_statistic_sees_a_small_gain_that_the_one_bit_per_task_judge_cannot():
    """250 functions: 8 easy, 40 of middling difficulty (per-sample p = .15), the rest unsolvable, so ~11% pass@4. A true
    gain of +.06 per sample on the middling 40 (about +1 point of per-sample rate, +2 points of pass@4). The same model is
    judged the registered way (one pass@4 bit per task, exact sign test) and with 16 samples per task (paired test over the
    per-task rates), 300 seeded repeats each, at the same two-sided .025 (Holm over 2)."""
    import random

    from medha.stats import sign_test

    rng, sig_bit, sig_rate, n, reps = random.Random(0), 0, 0, 250, 300
    ps = [0.9] * 8 + [0.15] * 40 + [0.0] * 202
    gain = [0.0] * 8 + [0.06] * 40 + [0.0] * 202
    for _ in range(reps):
        q = [min(1.0, p + g) for p, g in zip(ps, gain)]
        bit = lambda ps_: [int(rng.random() < 1 - (1 - p) ** 4) for p in ps_]
        t = sign_test(bit(q), bit(ps))
        sig_bit += int(t["p"] < 0.025 and t["wins"] > t["losses"])
        rate = lambda ps_: [sum(rng.random() < p for _ in range(16)) / 16 for p in ps_]
        d = [x - y for x, y in zip(rate(q), rate(ps))]
        m = sum(d) / n
        sd = (sum((x - m) ** 2 for x in d) / (n - 1)) ** 0.5
        sig_rate += int(m / (sd / n ** 0.5) > 2.24)                           # one-sided z at the same two-sided .025
    print(f"power, pass@4 bit + sign test: {sig_bit / reps:.2f}; 16 samples + paired test over tasks: {sig_rate / reps:.2f}")
    assert sig_rate / reps > sig_bit / reps + 0.3 and sig_rate / reps > 0.5, (sig_bit / reps, sig_rate / reps)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    pytest.importorskip("peft")
    tokenizers = pytest.importorskip("tokenizers")
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    d = tmp_path_factory.mktemp("tiny-rejudge")
    vocab = {chr(i) if 32 <= i < 127 else f"<0x{i:02X}>": i for i in range(256)}
    vocab.update({"<pad>": 256, "<eos>": 257, "<unk>": 258})
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Split(pattern="", behavior="isolated")
    tok.decoder = tokenizers.decoders.Fuse()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")
    fast.chat_template = ("{% for m in messages %}{{ m['content'] }}{% endfor %}"
                          "{% if add_generation_prompt %}\n>>{% endif %}")
    fast.save_pretrained(d)
    torch.manual_seed(0)
    LlamaForCausalLM(LlamaConfig(vocab_size=260, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                 num_attention_heads=4, num_key_value_heads=2, pad_token_id=256, eos_token_id=257,
                                 bos_token_id=257)).save_pretrained(d)
    return d


def test_judge_then_compare_end_to_end_on_a_tiny_model(tiny, tmp_path):
    data = tmp_path / "lf"
    data.mkdir()
    for name, fn in (("c001", lambda x: x[::-1]), ("c002", sorted), ("c003", lambda x: x + x[:1])):
        pairs = [[(i, i + 1, i + 2), None] for i in range(8)]
        ex = [{"input": str(list(p)), "target": str(list(fn(list(p))))} for p, _ in pairs]
        (data / f"{name}.json").write_text(json.dumps({"examples": ex}))
    out = tmp_path / "rj.json"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/eval/rejudge_persample.py"), "judge", "--model", str(tiny),
                        "--seed", "6", "--heldout", "1", "--external", str(data), "--k", "2", "--engine", "hf",
                        "--max-tokens", "8", "--workers", "2", "--out", str(out)], cwd=ROOT, capture_output=True,
                       text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    res = json.loads(out.read_text())
    ext, held = res["runs"]["base"]["external"], res["runs"]["base"]["heldout"]
    assert ext["names"] == ["c001", "c002", "c003"] and len(held["names"]) == 8
    assert all(0 <= c <= 2 for c in ext["counts"] + held["counts"]) and res["k"] == 2
    assert len(ext["parsed"]) == 3 and len(held["parsed"]) == 8                      # parse counts are recorded too
    assert all(c <= p <= 2 for c, p in zip(ext["counts"] + held["counts"], ext["parsed"] + held["parsed"]))
    v = tmp_path / "verdict"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/eval/rejudge_persample.py"), "compare", str(out), "--contrasts",
                        "base:base", "--out", str(v)], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    verdict = json.loads((v / "verdicts.json").read_text())
    t = verdict["parts"]["external"]["pass_rate"]["base:base"]
    assert t["n"] == 3 and t["p"] == 1.0 and (v / "report.md").exists()
    assert "tasks that differ (discordance)" in (v / "report.md").read_text()
    assert "parse rate" in (v / "report.md").read_text() and verdict["split"] == "all"


# ------------------------------------------------------------------ parse rate and the dev / test split (21d)
def test_dev_is_the_odd_numbered_functions_test_the_even_and_world_tasks_are_in_every_split():
    assert [rj.in_split(u, "dev") for u in ("c001", "c002", "c003", "c250")] == [True, False, True, False]
    assert [rj.in_split(u, "test") for u in ("c001", "c002", "c003", "c250")] == [False, True, False, True]
    assert all(rj.in_split(u, "all") for u in ("c001", "c002"))
    assert all(rj.in_split(u, sp) for u in ("3-17", "t12", "w4-0") for sp in ("dev", "test", "all"))
    with pytest.raises(ValueError, match="split"):
        rj.in_split("c001", "train")


def test_the_split_selects_the_functions_compared_and_leaves_world_tasks_alone():
    names = [f"c{i:03d}" for i in range(1, 41)]                                    # 20 odd, 20 even
    base = [4] * 40
    odd_gain = [6 if int(n[1:]) % 2 else 4 for n in names]                         # the arm gains only on odd functions
    files = [_file(s, 16, {**_runs(names, base, odd_gain), **{}}) for s in (1, 2)]
    for f in files:                                                                # add the same world tasks to every split
        for run in f["runs"]:
            f["runs"][run]["heldout"] = {"names": ["w0", "w1", "w2"], "counts": [1, 2, 3]}
    got = {sp: rj.compare(files, ["grpo-anchored:base"], split=sp) for sp in ("dev", "test", "all")}
    ext = {sp: v["parts"]["external"]["pass_rate"]["grpo-anchored:base"] for sp, v in got.items()}
    assert (ext["dev"]["n"], ext["test"]["n"], ext["all"]["n"]) == (20, 20, 40)
    assert ext["dev"]["wins"] == 20 and ext["dev"]["p"] < 0.01
    assert ext["test"]["wins"] == 0 and ext["test"]["p"] == 1.0 and ext["test"]["discordant"] == 0
    held = {sp: v["parts"]["heldout"]["pass_rate"]["grpo-anchored:base"]["n"] for sp, v in got.items()}
    assert held == {"dev": 3, "test": 3, "all": 3}
    assert got["dev"]["split"] == "dev" and got["dev"]["arms"]["external"]["base"]["tasks"] == 40       # 2 files x 20


def test_every_sample_is_checked_for_a_solve_function_and_parse_rate_is_separate_from_pass_rate():
    t = Task("t", (), [([1, 2], [2, 1]), ([3, 4], [4, 3])], [([5, 6], [6, 5]), ([1, 1], [1, 1])])
    solver = Solver(Cycle([REV, SORT, JUNK]), Executor(), samples=6, max_tokens=8)
    counts, parsed = rj.sample_stats(solver, [t], 6, workers=2)
    assert counts == [2] and parsed == [4]                    # 6 samples: 2 reversals pass, 2 sorts parse and fail, 2 are prose
    assert rj.pass_counts(solver, [t], 6) == counts           # the older entry point is unchanged


def test_the_arm_table_gives_parse_rate_and_the_pass_rate_among_parsed_pooled_over_seeds():
    names = ["c001", "c002", "c003", "c004"]
    run = {"external": {"names": names, "counts": [4, 0, 8, 0], "parsed": [16, 8, 16, 0]}}
    files = [_file(1, 16, {"base": run}), _file(2, 16, {"base": run})]
    a = rj.arm_stats(files, ("external",))["external"]["base"]
    assert a["tasks"] == 8 and a["pass_rate"] == pytest.approx(12 / 64)              # 24 / 128 over two seeds
    assert a["parse_rate"] == pytest.approx(40 / 64) and a["pass_given_parsed"] == pytest.approx(12 / 40)
    dev = rj.arm_stats(files, ("external",), "dev")["external"]["base"]              # c001 and c003
    assert dev["tasks"] == 4 and dev["parse_rate"] == 1.0 and dev["pass_given_parsed"] == pytest.approx(12 / 32)
    old = {"external": {"names": names, "counts": [4, 0, 8, 0]}}                      # a file from before the parse counts
    o = rj.arm_stats([_file(1, 16, {"base": old})], ("external",))["external"]["base"]
    assert o["parse_rate"] is None and o["pass_given_parsed"] is None and o["pass_rate"] == pytest.approx(12 / 64)
    mixed = rj.arm_stats([_file(1, 16, {"base": run}), _file(2, 16, {"base": old})], ("external",))["external"]["base"]
    assert mixed["parse_rate"] is None                                               # one file lacks it: no half-true figure


def test_the_command_takes_split_and_the_report_names_it_and_the_parse_rate(tmp_path):
    names = [f"c{i:03d}" for i in range(1, 21)]
    run = {"external": {"names": names, "counts": [4] * 20, "parsed": [10] * 20}}
    better = {"external": {"names": names, "counts": [6 if i % 2 == 0 else 4 for i in range(20)], "parsed": [12] * 20}}
    f = tmp_path / "rj.json"
    f.write_text(json.dumps(_file(1, 16, {"base": run, "grpo-anchored": better})))
    out = tmp_path / "v"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/eval/rejudge_persample.py"), "compare", str(f), "--contrasts",
                        "grpo-anchored:base", "--split", "dev", "--out", str(out)], cwd=ROOT, capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0, r.stderr
    v = json.loads((out / "verdicts.json").read_text())
    assert v["split"] == "dev" and v["parts"]["external"]["pass_rate"]["grpo-anchored:base"]["n"] == 10
    md = (out / "report.md").read_text()
    assert "split dev" in md and "| base | 10 | 0.250 | 0.625 | 0.400 |" in md       # 4/16, 10/16, 4/10
    assert "| grpo-anchored | 10 | 0.375 | 0.750 | 0.500 |" in md                  # 6/16, 12/16, 6/12
    bad = subprocess.run([sys.executable, str(ROOT / "scripts/eval/rejudge_persample.py"), "compare", str(f), "--split", "train",
                          "--out", str(tmp_path / "x")], cwd=ROOT, capture_output=True, text=True)
    assert bad.returncode != 0
