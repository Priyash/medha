"""Items 3-6 of research/FRONTIER_REVIEW.md: tasks the model proposes (filtered by novelty and learnability), GRPO on the
verifier's graded reward, test-time training, the self-play loop, its pre-registered reader, and the power analysis."""

import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

from medha.compounding.backends import Completion, LLMBackend
from medha.compounding.dsl import Task, TaskGenerator
from medha.compounding.proposer import (LibraryProposer, NoveltyFilter, graded_reward, learnable, measure,
                                        proposer_reward, task_from_program)
from medha.compounding.rl import group_advantages
from medha.compounding.sandbox import Executor
from medha.compounding.solver import Solver
from medha.compounding.ttt import leave_one_out
from medha.stats import sign_test_power, tasks_needed

ROOT = Path(__file__).resolve().parents[1]
EX = Executor()


class Canned(LLMBackend):
    """Answers drawn from a fixed list (each prompt gets the same draw sequence): a stand-in for a model's samples."""
    name = "canned"

    def __init__(self, answers, seed=0):
        self.answers, self.rng = answers, random.Random(seed)

    def generate(self, prompt, n, max_tokens, temperature):
        return [Completion(self.rng.choice(self.answers), 10, 10) for _ in range(n)]


REV = "```python\ndef solve(xs):\n    return xs[::-1]\n```"
SORT = "```python\ndef solve(xs):\n    return sorted(xs)\n```"
JUNK = "I am not sure."


def test_a_proposed_program_becomes_a_task_that_is_correct_by_construction():
    p = task_from_program("def solve(xs):\n    return [x * 2 + 1 for x in xs]\n", EX, random.Random(0))
    assert p is not None and len(p.task.examples) == 4 and len(p.task.tests) == 8
    assert all(y == [x * 2 + 1 for x in xs] for xs, y in p.task.examples + p.task.tests)


@pytest.mark.parametrize("code", [
    "def solve(xs):\n    return xs\n",                       # the identity
    "def solve(xs):\n    return [1, 2]\n",                   # a constant
    "def solve(xs):\n    return []\n",                       # empty
    "def solve(xs):\n    import os\n    return xs\n",        # fails the static check
    "def solve(xs):\n    return xs[100]\n",                  # crashes
    "def solve(xs):\n    return 'abc'\n",                    # not a list of integers
])
def test_trivial_unsafe_or_broken_proposals_are_refused(code):
    assert task_from_program(code, EX, random.Random(0)) is None


def test_novelty_is_behavioural_so_a_renamed_function_is_not_new():
    nf = NoveltyFilter()
    a = task_from_program("def solve(xs):\n    return [x + 1 for x in xs]\n", EX, random.Random(0))
    b = task_from_program("def solve(ys):\n    out = []\n    for y in ys:\n        out.append(1 + y)\n    return out\n",
                          EX, random.Random(1))
    assert nf.keep(a) and not nf.keep(b)
    world = TaskGenerator(0).task(2)
    nf.add_task(world)                                   # a world task's behaviour blocks a proposal computing it
    from medha.compounding.dsl import run_steps
    from medha.compounding.proposer import PROBES, fingerprint
    assert fingerprint([run_steps(world.steps, list(x)) for x in PROBES]) in nf.seen


def test_measure_gives_the_pass_rate_and_graded_rewards_and_the_filter_keeps_the_middle():
    task = task_from_program("def solve(xs):\n    return xs[::-1]\n", EX, random.Random(3)).task
    solver = Solver(Canned([REV, SORT, JUNK], seed=1), EX, samples=8)
    rate, samples = measure(solver, task, 30)
    assert 0.0 < rate < 1.0 and len(samples) == 30
    assert {round(r, 3) for t, r in samples if t == REV} == {1.0} and all(r == 0.0 for t, r in samples if t == JUNK)
    assert all(0.0 <= r < 1.0 for t, r in samples if t == SORT)          # partial credit, never a pass
    assert learnable(0.3) and not learnable(0.0) and not learnable(0.9)
    assert proposer_reward(0.25) == 0.75 and proposer_reward(0.0) == 0.0 and proposer_reward(1.0) == 0.0


def test_graded_reward_counts_hidden_tests_and_pays_nothing_for_hard_coding_the_examples():
    t = Task("t", (), [([1, 2], [2, 1]), ([3, 4], [4, 3])], [([5, 6], [6, 5]), ([1, 1], [1, 1])])
    assert graded_reward(EX, t, REV) == 1.0
    assert graded_reward(EX, t, SORT) == 0.5                              # one of two hidden tests ([1, 1])
    assert graded_reward(EX, t, JUNK) == 0.0
    cheat = ("```python\ndef solve(xs):\n    if xs == [1, 2]:\n        return [2, 1]\n    if xs == [3, 4]:\n"
             "        return [4, 3]\n    return [0]\n```")
    assert graded_reward(EX, t, cheat) == 0.0                             # the examples alone earn nothing


def test_the_library_proposer_recombines_known_pieces():
    props = LibraryProposer([], EX, seed=0).propose([], 20)
    assert props and all(p.source == "library" for p in props)


def test_group_advantages_are_normalised_and_a_flat_group_is_dropped():
    adv = group_advantages([1.0, 0.0, 0.0, 1.0])
    assert abs(sum(adv)) < 1e-9 and adv[0] > 0 > adv[1]
    assert group_advantages([0.5, 0.5, 0.5]) is None and group_advantages([1.0]) is None


def test_leave_one_out_uses_only_the_shown_examples():
    t = Task("t", (), [([1], [1]), ([2], [2]), ([3], [3])], [([9], [9])])
    v = leave_one_out(t)
    assert len(v) == 3 and all(len(x.examples) == 2 and len(x.tests) == 1 for x in v)
    assert all(([9], [9]) not in x.examples + x.tests for x in v)        # the hidden test never leaks
    assert leave_one_out(Task("s", (), [([1], [1]), ([2], [2])], [])) == []


def test_power_is_at_most_the_level_without_an_effect_and_grows_with_tasks():
    assert sign_test_power(200, 0.3, 0.5, 0.05) <= 0.026
    assert sign_test_power(100, 0.3, 0.75) < sign_test_power(300, 0.3, 0.75)
    small, big = tasks_needed(0.2, 0.65, m=3), tasks_needed(0.2, 0.8, m=3)
    assert big < small and sign_test_power(big, 0.2, 0.8, m=3) >= 0.8


# ------------------------------------------------------------------ on a tiny model (transformers + peft)

@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    pytest.importorskip("peft")
    tokenizers = pytest.importorskip("tokenizers")
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    d = tmp_path_factory.mktemp("tiny-rl")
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


def _load(d):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    return AutoModelForCausalLM.from_pretrained(d), AutoTokenizer.from_pretrained(d)


def test_grpo_moves_the_policy_toward_the_rewarded_answer_and_keeps_the_base(tiny):
    import torch
    from medha.compounding.rl import GRPOTrainer

    model, tok = _load(tiny)
    tr = GRPOTrainer(model, tok, lr=5e-3, beta=0.0, checkpointing=False)
    good, bad, prompt = "return xs[::-1]", "return sorted(xs)", "task: reverse\n>>"

    def gap():
        ids_g, s_g = tr._encode(prompt, good)
        ids_b, s_b = tr._encode(prompt, bad)
        with torch.no_grad():
            lg, cg = tr._token_logps(tr.model, [ids_g], [s_g])
            lb, cb = tr._token_logps(tr.model, [ids_b], [s_b])
        return float(lg.sum()) / cg[0] - float(lb.sum()) / cb[0]

    before = gap()
    for _ in range(5):
        rep = tr.step([(prompt, [good, bad, good, bad], [1.0, 0.0, 1.0, 0.0])])
    assert gap() > before + 0.1 and rep.groups == 1 and rep.skipped == 0
    assert tr.step([(prompt, [good, bad], [0.5, 0.5])]).groups == 0       # no spread, no update
    with torch.no_grad(), tr.model.disable_adapter():
        ids, s = tr._encode(prompt, good)
        base_now, _ = tr._token_logps(tr.model, [ids], [s])
    fresh, _ = _load(tiny)
    ref = GRPOTrainer(fresh, tok, checkpointing=False)
    with torch.no_grad(), ref.model.disable_adapter():
        base_then, _ = ref._token_logps(ref.model, [ids], [s])
    assert torch.allclose(base_now, base_then, atol=1e-6)                 # the reference is the untouched base


def test_test_time_training_leaves_the_base_unchanged(tiny):
    import torch
    from medha.compounding.backends import HFBackend
    from medha.compounding.ttt import test_time_solve

    model, tok = _load(tiny)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    task = Task("t", (), [([1, 2], [2, 1]), ([3, 4], [4, 3]), ([5, 6], [6, 5])], [([7, 8], [8, 7])])
    make = lambda m: Solver(HFBackend.from_model(m, tok), EX, samples=2, max_tokens=8)
    res = test_time_solve(model, tok, make, task, k=2, g=2, steps=1)
    assert res.steps == 1 and res.variant_samples == 6 and res.final_samples == 2
    after = model.state_dict()
    assert set(after) == set(before) and all(torch.equal(before[k], after[k]) for k in before)
    from peft import LoraConfig, get_peft_model
    peft = get_peft_model(model, LoraConfig(r=2, target_modules=["q_proj"]))
    with pytest.raises(ValueError, match="plain model"):
        test_time_solve(peft, tok, make, task)


def test_the_self_play_loop_runs_every_part_and_records_it(tiny):
    from medha.compounding.selfplay import SelfPlay, arm_config

    model, tok = _load(tiny)
    canned = Canned([REV, SORT, JUNK, "```python\ndef solve(xs):\n    return [x + 3 for x in xs]\n```"], seed=2)
    make = lambda m: Solver(canned, EX, samples=4, max_tokens=8)
    held = TaskGenerator(5).batch([1, 2, 1, 2])
    cfg = arm_config("grpo-selfplay-az", rounds=2, steps=2, g=4, proposals=8, eval_k=2, lr=1e-3, lo=0.0, hi=1.0)
    sp = SelfPlay(model, tok, make, TaskGenerator(3, grammar="growing"), held, [], cfg, log=lambda *_: None)
    recs = sp.run()
    assert [r.round for r in recs] == [-1, 0, 1] and recs[0].eval and recs[-1].eval and not recs[1].eval
    assert recs[1].proposals["asked"] == 8 and recs[1].proposals["valid"] >= 1          # 2 prompts x 4
    assert all(len(r.steps) == 2 for r in recs[1:]) and all(r.samples > 0 for r in recs[1:])
    assert "heldout" in recs[-1].eval and len(recs[-1].eval["heldout"]["solved"]) == 4


def test_the_sft_control_learns_only_from_full_passes(tiny):
    from medha.compounding.selfplay import SelfPlay, arm_config

    model, tok = _load(tiny)
    sp = SelfPlay(model, tok, lambda m: None, TaskGenerator(3), [], [], arm_config("sft-world"), log=lambda *_: None)
    rep = sp._update([("p\n>>", [REV, SORT, JUNK], [1.0, 0.25, 0.0]), ("q\n>>", [SORT], [0.25])])
    assert rep["groups"] == 1 and rep["skipped"] == 1 and rep["tokens"] > 0


def test_the_self_play_script_writes_its_report_and_adapter(tiny, tmp_path):
    out = tmp_path / "sp"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/run/run_selfplay.py"), "--model", str(tiny), "--arm",
                        "grpo-selfplay", "--rounds", "1", "--steps", "1", "--g", "2", "--proposals", "2",
                        "--heldout", "1", "--eval-k", "1", "--max-tokens", "8", "--out", str(out)],
                       cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    rep = json.loads((out / "report.json").read_text())
    assert rep["arm"] == "grpo-selfplay" and [x["round"] for x in rep["rounds"]] == [-1, 0]
    assert len(rep["rounds"][0]["eval"]["heldout"]["solved"]) == 8 and (out / "adapter").exists()


def _report(tmp, model, seed, arm, ext_base, ext_final):
    d = tmp / f"{model}-{arm}-{seed}"
    d.mkdir(parents=True)
    ev = lambda s: {"external": {"pass": sum(s) / len(s), "solved": s, "k": 4}}
    (d / "report.json").write_text(json.dumps({"model": model, "seed": seed, "arm": arm, "rounds": [
        {"round": -1, "eval": ev(ext_base)}, {"round": 0, "eval": ev(ext_final), "samples": 10}]}))
    return d / "report.json"


def test_the_selfplay_reader_needs_supply_and_growth_on_the_external_benchmark(tmp_path):
    rd = subprocess.run
    base, world, lib, sft = [0] * 40, [1] * 10 + [0] * 30, [1] * 12 + [0] * 28, [1] * 5 + [0] * 35
    full = [1] * 30 + [0] * 10
    paths = []
    for seed in (1, 2, 3):
        paths += [_report(tmp_path, "m", seed, "sft-world", base, sft), _report(tmp_path, "m", seed, "grpo-world", base, world),
                  _report(tmp_path, "m", seed, "grpo-library", base, lib),
                  _report(tmp_path, "m", seed, "grpo-selfplay", base, full)]
    r = rd([sys.executable, str(ROOT / "scripts/eval/selfplay_report.py"), *map(str, paths), "--out", str(tmp_path / "o")],
           capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    v = json.loads((tmp_path / "o" / "verdicts.json").read_text())
    assert v["decided_on"] == "external" and v["headline"]
    s = v["verdicts"]["external"]["significant"]
    assert s["H1 learner"] and s["H2 supply"] and s["H3 beyond"] and s["H4 growth"]
    r = rd([sys.executable, str(ROOT / "scripts/eval/selfplay_report.py"), *map(str, paths[:8]), "--out", str(tmp_path / "p")],
           capture_output=True, text=True, timeout=300)
    assert not json.loads((tmp_path / "p" / "verdicts.json").read_text())["headline"]     # two replicates: incomplete


def test_training_then_a_separate_batched_judge_merges_into_the_report_and_caches_the_base(tiny, tmp_path):
    out = tmp_path / "sp2"
    args = [sys.executable, str(ROOT / "scripts/run/run_selfplay.py"), "--model", str(tiny), "--arm", "grpo-world",
            "--rounds", "1", "--steps", "1", "--g", "2", "--heldout", "1", "--eval-k", "1", "--max-tokens", "8",
            "--judge", "hf", "--seed", "4", "--out", str(out)]
    r = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    rep = json.loads((out / "report.json").read_text())
    assert [x["round"] for x in rep["rounds"]] == [-1, 0]
    assert len(rep["rounds"][0]["eval"]["heldout"]["solved"]) == 8 and rep["rounds"][-1]["eval"]["heldout"]
    cache = out.parent / f"base-{str(tiny).replace('/', '_')}-s4.json"
    assert cache.exists() and json.loads(cache.read_text())["eval"] == rep["rounds"][0]["eval"]


def test_the_amended_rungs_fit_a_free_kaggle_session_and_colab_and_the_v1_rungs_are_gone():
    import importlib.util
    from medha.compute import RUNGS, rung
    from medha.compute.hardware import flavor
    from medha.compute.runners.launch import LaunchPlan, _hours

    spec = importlib.util.spec_from_file_location("gpu_run", ROOT / "scripts/infra/gpu_run.py")
    gpu_run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gpu_run)
    est = gpu_run.estimator()
    for name in ("selfplay-canary", "selfplay2-canary", "selfplay2-4b-s1-world", "selfplay2-4b-s3-anchored"):
        fits, hours, _ = _hours(est, LaunchPlan(rung(name), "x", "src"), "kaggle-t4")
        assert fits and hours < 11.5, (name, hours)
        assert est.estimate(rung(name), flavor("colab-a100")).fits
    assert not est.estimate(rung("selfplay2-4b-s1-world"), flavor("colab-l4")).fits     # no room for the server
    assert not any(n.startswith(("selfplay-4b-", "selfplay-qwen", "selfplay-phi", "ttt-")) for n in RUNGS)


def test_the_selfplay_canary_check_needs_proposals_updates_and_both_yardstick_parts(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("canary_check", ROOT / "scripts/eval/canary_check.py")
    cc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cc)
    d = tmp_path / "c"
    (d / "adapter").mkdir(parents=True)
    ev = {"heldout": {"solved": [0, 1]}, "external": {"solved": [1, 0, 0]}}
    good = {"rounds": [{"round": -1, "eval": ev}, {"round": 0, "steps": [{}], "proposals": {"asked": 6, "valid": 6,
                                                                                       "new": 3}, "eval": ev}]}
    (d / "report.json").write_text(json.dumps(good))
    assert cc.check_selfplay(d) == []
    bad = {"rounds": [{"round": 0, "steps": [], "proposals": {}, "eval": {"heldout": {"solved": [0]}}}]}
    (d / "report.json").write_text(json.dumps(bad))
    f = cc.check_selfplay(d)
    assert any("round -1" in x for x in f) and any("no updates" in x for x in f) and any("proposer" in x for x in f)
    good["rounds"][1]["proposals"] = {"asked": 24, "valid": 24, "new": 3}      # the 14 Dec canary's funnel
    (d / "report.json").write_text(json.dumps(good))
    assert any("mostly repeats" in x for x in cc.check_selfplay(d))


# ------------------------------------------------------------------ the vLLM rollout server (a local stub of its API)

class _Stub:
    """vLLM's OpenAI-compatible endpoints as the rollout client uses them, recording every request."""

    def __init__(self):
        import http.server
        import threading

        self.calls = []
        stub = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                self.send_response(200 if self.path == "/health" else 404)
                self.end_headers()

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stub.calls.append((self.path, body))
                out = {}
                if self.path == "/v1/completions":
                    n, ps = body["n"], body["prompt"]
                    out = {"choices": [{"index": i * n + j, "text": f"{body['model']}|{p[-3:]}|{j}"}
                                       for i, p in enumerate(ps) for j in range(n)][::-1]}       # any order
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(out).encode())

        self.httpd = http.server.HTTPServer(("127.0.0.1", 0), H)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()


def test_the_rollout_client_loads_each_adapter_once_and_groups_batched_completions():
    from medha.compounding.rollout_server import RolloutServer
    stub = _Stub()
    srv = RolloutServer("Qwen/Qwen3-4B", port=stub.port)
    assert srv.healthy()
    assert srv.complete(["aaa", "bbb"], 2, 8, 1.0) == [["Qwen/Qwen3-4B|aaa|0", "Qwen/Qwen3-4B|aaa|1"],
                                                       ["Qwen/Qwen3-4B|bbb|0", "Qwen/Qwen3-4B|bbb|1"]]   # the base
    assert srv.load_adapter("/tmp/a0") == "policy-1" and srv.load_adapter("/tmp/a1") == "policy-2"
    assert srv.complete(["ccc"], 1, 8, 1.0) == [["policy-2|ccc|0"]]                            # the newest adapter
    paths = [c[0] for c in stub.calls]
    assert paths.count("/v1/load_lora_adapter") == 2 and paths.count("/v1/unload_lora_adapter") == 1
    assert ("/v1/unload_lora_adapter", {"lora_name": "policy-1"}) in stub.calls
    stub.httpd.shutdown()


def test_the_rollout_server_is_local_only_and_self_play_jobs_install_vllm():
    from medha.compounding.rollout_server import RolloutServer
    from medha.compute import rung
    import importlib
    L = importlib.import_module("medha.compute.runners.launch")

    cmd = RolloutServer("m", quantization="bitsandbytes").command()
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1" and "--enable-lora" in cmd and "--disable-log-requests" not in cmd
    assert cmd[cmd.index("--quantization") + 1] == "bitsandbytes"
    src = Path(L.__file__).read_text()
    assert '"selfplay", "ttt", "census")' in src                           # vllm is installed for self-play and census jobs
    a = rung("selfplay2-canary").steps[0].argv()
    assert a[a.index("--rollouts") + 1] == "vllm" and a[a.index("--arm") + 1] == "grpo-anchored"


def test_anchored_proposals_step_towards_failed_tasks():
    from medha.compounding.proposer import TaskProposer
    targets = [Task("t", (), [([1, 2, 3], [6]), ([4], [4]), ([2, 2], [4])], [])]
    p = TaskProposer(None).prompt(targets, anchored=True)
    assert "cannot yet solve" in p and "[1, 2, 3] -> [6]" in p and "stepping stone" in p
    assert "cannot yet solve" not in TaskProposer(None).prompt(targets)


def test_entropy_is_recorded_and_a_collapse_stops_the_run(tiny):
    from medha.compounding.selfplay import SelfPlay, arm_config
    model, tok = _load(tiny)
    canned = Canned([REV, SORT, JUNK], seed=4)
    make = lambda m: Solver(canned, EX, samples=4, max_tokens=8)
    cfg = arm_config("grpo-world-v2", rounds=3, steps=2, g=4, eval_k=1, lr=1e-3, min_entropy=1e9, collapse_run=3,
                     lo=0.0, hi=1.0, eval_rounds=())
    sp = SelfPlay(model, tok, make, TaskGenerator(3), [], [], cfg, log=lambda *_: None)
    recs = sp.run()
    used = [st for r in recs for st in r.steps if st["groups"]]
    assert used and all(st["entropy"] > 0 for st in used)
    assert recs[-1].stopped.startswith("entropy collapse") and len(recs) < 3        # stopped before the last round
    from medha.compounding.selfplay import SelfPlayConfig
    assert SelfPlayConfig().min_entropy == 0.0 and SelfPlayConfig().collapse_ratio == 0.1   # relative by default


def test_the_amended_rungs_take_250_updates_on_a_rollout_server_one_arm_each():
    from medha.compute import rung
    from medha.compounding.selfplay import ARMS
    assert ARMS["grpo-anchored"]["anchor"] and ARMS["grpo-world-v2"]["beta"] == 0.001
    for seed in (1, 2, 3):
        for tag in ("world", "anchored"):
            (st,) = rung(f"selfplay2-4b-s{seed}-{tag}").steps
            assert st.cycles * st.sp_steps == 250 and st.sp_rollouts == "vllm" and st.external == 250


def test_the_amended_reader_decides_on_the_two_arms(tmp_path):
    base, world, anch = [0] * 40, [1] * 10 + [0] * 30, [1] * 30 + [0] * 10
    paths = []
    for seed in (1, 2, 3):
        paths += [_report(tmp_path, "m", seed, "grpo-world-v2", base, world), _report(tmp_path, "m", seed, "grpo-anchored",
                                                                                      base, anch)]
    r = subprocess.run([sys.executable, str(ROOT / "scripts/eval/selfplay_report.py"), *map(str, paths), "--amended",
                        "--out", str(tmp_path / "o")], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    v = json.loads((tmp_path / "o" / "verdicts.json").read_text())
    assert v["headline"] and set(v["verdicts"]["external"]["tests"]) == {"H2 supply", "H4 growth"}


def test_proposals_are_spread_over_prompts_with_their_own_anchors_and_avoid_lists(tiny):
    from medha.compounding.selfplay import SelfPlay, arm_config

    seen = []

    class Rec(Canned):
        def generate_batch(self, prompts, n, max_tokens, temperature):
            seen.extend(prompts)
            return super().generate_batch(prompts, n, max_tokens, temperature)

    model, tok = _load(tiny)
    rec = Rec(["```python\ndef solve(xs):\n    return [x * 3 for x in xs]\n```"])
    sp = SelfPlay(model, tok, lambda m: Solver(rec, EX, samples=4, max_tokens=8), TaskGenerator(3), [], [],
                  arm_config("grpo-anchored", proposals=24, eval_rounds=()), log=lambda *_: None)
    sp.failed = TaskGenerator(9).batch([2, 3, 4, 5, 2, 3, 4, 5])
    stats, sampled, _ = sp._refill(Solver(rec, EX, samples=4, max_tokens=8))
    props = [p for p in seen if "cannot yet solve" in p]
    assert len(props) == 6 and len(set(props)) > 1 and stats["asked"] == 24     # 6 prompts x 4, not one prompt


def test_every_judge_that_serves_adapters_asks_vllm_for_a_4k_context():
    """14 Dec canary 2: the judge's default 16k context left 1.89 GiB of KV cache beside LoRA and CUDA graphs on a T4, and
    vLLM refused to start. Prompts and answers stay under ~1,500 tokens."""
    for f in ("scripts/eval/judge_selfplay.py", "scripts/eval/bench_listfn.py", "scripts/eval/judge_students.py"):
        assert "max_model_len=4096" in (ROOT / f).read_text(), f


def test_the_collapse_alarm_is_relative_so_ordinary_sharpening_does_not_stop_a_run():
    from medha.compounding.selfplay import SelfPlay, arm_config
    sp = SelfPlay.__new__(SelfPlay)
    sp.cfg, sp.on_update, sp._low_entropy, sp._entropies = arm_config("grpo-world-v2"), None, 0, []
    from medha.compounding.rl import StepReport

    class T:
        def __init__(self, ents):
            self.ents = iter(ents)

        def step(self, groups):
            return StepReport(0, 0, 0, 1, 0, 1, 0.5, next(self.ents))

    sp.trainer = T([0.08, 0.07, 0.07, 0.06, 0.06] + [0.03] * 10 + [0.003] * 5)   # sharpening, then a real collapse
    for _ in range(15):
        sp._update([])
    assert sp._low_entropy == 0                                     # sharpening to 0.03 is healthy: no alarm
    for _ in range(5):
        sp._update([])
    assert sp._low_entropy == 5                                     # below a tenth of the start, five in a row


def test_checkpoints_are_judged_with_base_and_final_into_a_learning_curve(tiny, tmp_path):
    out = tmp_path / "curve"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/run/run_selfplay.py"), "--model", str(tiny), "--arm",
                        "grpo-world-v2", "--rounds", "3", "--steps", "1", "--g", "2", "--heldout", "1", "--eval-k", "1",
                        "--max-tokens", "8", "--judge", "hf", "--checkpoint-every", "1", "--seed", "6", "--out", str(out)],
                       cwd=ROOT, capture_output=True, text=True, timeout=1200)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    rep = json.loads((out / "report.json").read_text())
    assert [c["rounds"] for c in rep["curve"]] == [0, 1, 2, 3]              # base, after rounds 1 and 2, final
    assert all(len(c["eval"]["heldout"]["solved"]) == 8 for c in rep["curve"])
    assert rep["curve"][0]["eval"] == rep["rounds"][0]["eval"] and rep["curve"][-1]["eval"] == rep["rounds"][-1]["eval"]
    assert (out / "ckpt" / "round-1").exists() and not (out / "ckpt" / "round-3").exists()   # the last is the adapter
    import importlib.util
    spec = importlib.util.spec_from_file_location("canary_check", ROOT / "scripts/eval/canary_check.py")
    cc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cc)
    assert not any("learning curve" in f for f in cc.check_selfplay(out))


def test_seeds_2_and_3_carry_the_half_way_checkpoint_and_still_fit_kaggle():
    import importlib.util
    from medha.compute import rung
    from medha.compute.runners.launch import LaunchPlan, _hours
    spec = importlib.util.spec_from_file_location("gpu_run", ROOT / "scripts/infra/gpu_run.py")
    gpu_run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gpu_run)
    for name, every in (("selfplay2-4b-s1-world", None), ("selfplay2-4b-s2-world", "5"), ("selfplay2-4b-s3-anchored", "5"),
                        ("selfplay2-canary", "1")):
        a = rung(name).steps[0].argv()
        assert (a[a.index("--checkpoint-every") + 1] if "--checkpoint-every" in a else None) == every, name
        fits, hours, _ = _hours(gpu_run.estimator(), LaunchPlan(rung(name), "x", "src"), "kaggle-t4")
        assert fits and hours < 11.5, (name, hours)


def test_the_reader_reports_curves_and_the_second_halfs_gain_without_deciding_on_them(tmp_path):
    base, world, anch = [0] * 40, [1] * 10 + [0] * 30, [1] * 30 + [0] * 10
    mid = [1] * 20 + [0] * 20
    paths = []
    for seed in (1, 2, 3):
        for arm, final in (("grpo-world-v2", world), ("grpo-anchored", anch)):
            p = _report(tmp_path, "m", seed, arm, base, final)
            if seed > 1:                                                        # seed 1 has no checkpoints
                r = json.loads(p.read_text())
                ev = lambda s: {"external": {"pass": sum(s) / len(s), "solved": s, "k": 4}}
                r["curve"] = [{"rounds": 0, "eval": ev(base)}, {"rounds": 5, "eval": ev(mid)},
                              {"rounds": 10, "eval": ev(final)}]
                p.write_text(json.dumps(r))
            paths.append(p)
    out = subprocess.run([sys.executable, str(ROOT / "scripts/eval/selfplay_report.py"), *map(str, paths), "--amended",
                          "--out", str(tmp_path / "o")], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    md = (tmp_path / "o" / "report.md").read_text()
    assert "Learning curves (reported, not decided on)" in md and "r5: external 0.500" in md
    assert "grpo-anchored, the second half's gain on external (final vs half-way, pooled): 20 / 0" in md
    assert json.loads((tmp_path / "o" / "verdicts.json").read_text())["headline"]     # the decision is unchanged


# ------------------------------------------------------------------ 15 Dec: the pre-mortem's launch-blocking defects

def _stub_server(statuses, body=b""):
    import http.server
    import threading

    calls = []

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            code = statuses.pop(0) if statuses else 200
            calls.append(code)
            self.send_response(code)
            self.end_headers()
            if code == 200:
                self.wfile.write(json.dumps({"choices": [{"index": 0, "text": "ok"}]}).encode())
            elif body:
                self.wfile.write(body)

    httpd = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, calls


def test_the_rollout_client_retries_transient_errors_and_fails_fast_on_client_errors_and_a_dead_server():
    import urllib.error
    from types import SimpleNamespace

    from medha.compounding.rollout_server import RolloutError, RolloutServer

    httpd, calls = _stub_server([503, 502])                                    # two transient failures, then success
    srv = RolloutServer("m", port=httpd.server_address[1])
    srv.backoff = 0.0
    assert srv.complete(["p"], 1, 8, 1.0) == [["ok"]] and calls == [503, 502, 200]
    httpd2, calls2 = _stub_server([500] * 10)                                  # never recovers: RolloutError, 4 attempts
    srv2 = RolloutServer("m", port=httpd2.server_address[1])
    srv2.backoff = 0.0
    with pytest.raises(RolloutError, match="after 4 attempts"):
        srv2.complete(["p"], 1, 8, 1.0)
    assert calls2 == [500] * 4
    httpd3, calls3 = _stub_server([404])                                       # a client error is final: no retry
    srv3 = RolloutServer("m", port=httpd3.server_address[1])
    srv3.backoff = 0.0
    with pytest.raises(urllib.error.HTTPError):
        srv3.complete(["p"], 1, 8, 1.0)
    assert calls3 == [404]
    srv4 = RolloutServer("m", port=httpd.server_address[1])
    srv4.proc = SimpleNamespace(poll=lambda: 1, returncode=1)                  # the process is gone: nothing is sent
    n = len(calls)
    with pytest.raises(RolloutError, match="exited"):
        srv4.complete(["p"], 1, 8, 1.0)
    assert len(calls) == n
    httpd5, _ = _stub_server([400], body=b"The lora adapter 'x' has already been loaded")
    srv5 = RolloutServer("m", port=httpd5.server_address[1])                   # a retry whose first attempt had worked
    srv5.backoff = 0.0
    assert srv5.load_adapter("/tmp/a") == "policy-1"
    for h in (httpd, httpd2, httpd3, httpd5):
        h.shutdown()


def test_a_non_finite_gradient_skips_the_step_and_the_adapter_stays_finite(tiny, monkeypatch):
    import torch
    from medha.compounding.rl import GRPOTrainer

    model, tok = _load(tiny)
    tr = GRPOTrainer(model, tok, lr=5e-3, beta=0.0, checkpointing=False)
    group = [("task\n>>", ["return xs", "return sorted(xs)"], [1.0, 0.0])]
    before = [p.detach().clone() for p in tr.params]
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda params, max_norm: torch.tensor(float("inf")))
    rep = tr.step(group)
    assert rep.nonfinite and rep.groups == 1                                   # flagged, and counted as informative
    assert all(torch.equal(a, b) for a, b in zip(before, tr.params))           # but the weights did not move
    assert all(p.grad is None for p in tr.params)                               # and no poisoned gradient is left behind
    monkeypatch.undo()
    ok = tr.step(group)
    assert not ok.nonfinite and ok.grad_norm > 0 and any(not torch.equal(a, b) for a, b in zip(before, tr.params))
    assert all(torch.isfinite(p).all() for p in tr.params)


def test_the_loop_stops_at_the_deadline_before_the_judges_reserve_and_when_asked(tiny):
    import time

    from medha.compounding.selfplay import SelfPlay, arm_config

    model, tok = _load(tiny)
    make = lambda m: Solver(Canned([REV, SORT, JUNK], seed=3), EX, samples=4, max_tokens=8)
    cfg = arm_config("grpo-world-v2", rounds=3, steps=2, g=4, eval_rounds=(), deadline=time.time() + 600, reserve_s=3300)
    sp = SelfPlay(model, tok, make, TaskGenerator(3), [], [], cfg, log=lambda *_: None)
    recs = sp.run()                                                             # 10 minutes left, 55 kept for the judge
    assert len(recs) == 1 and recs[0].stopped.startswith("deadline") and not recs[0].steps
    sp2 = SelfPlay(model, tok, make, TaskGenerator(3), [], [], arm_config("grpo-world-v2", rounds=3, steps=2, g=4,
                                                                         eval_rounds=()), log=lambda *_: None)
    sp2.request_stop("SIGTERM")
    assert sp2.run()[-1].stopped == "stopped: SIGTERM"


def test_every_update_trains_on_the_same_number_of_tasks_whatever_the_pool_holds(tiny, monkeypatch):
    import medha.compounding.rl as rl
    from medha.compounding.selfplay import SelfPlay, arm_config

    seen = []
    monkeypatch.setattr(rl, "rollout", lambda solver, tasks, g: seen.append(len(tasks)) or
                        [("p", ["a"] * g, [0.0] * g) for _ in tasks])
    for arm in ("grpo-anchored", "grpo-world-v2"):
        seen.clear()
        model, tok = _load(tiny)
        cfg = arm_config(arm, rounds=1, steps=3, g=4, eval_rounds=(), proposals=4)     # the proposer yields nothing valid
        SelfPlay(model, tok, lambda m: Solver(Canned([JUNK]), EX, samples=4, max_tokens=8), TaskGenerator(3), [], [], cfg,
                 log=lambda *_: None).run()
        assert seen == [8, 8, 8], (arm, seen)           # the anchored arm used to get 4 here: a confound for H2


def test_world_draws_never_repeat_a_heldout_behaviour_and_dead_proposals_retire(tiny):
    from types import SimpleNamespace as NS

    from medha.compounding.dsl import run_steps
    from medha.compounding.proposer import PROBES, fingerprint
    from medha.compounding.selfplay import SelfPlay, arm_config

    heldout = TaskGenerator(5, grammar="growing").batch([1] * 12)
    held = {fingerprint([run_steps(t.steps, list(x)) for x in PROBES]) for t in heldout}
    model, tok = _load(tiny)
    sp = SelfPlay(model, tok, lambda m: None, TaskGenerator(7, grammar="growing"), heldout, [], arm_config("grpo-world-v2"),
                  log=lambda *_: None)
    sp.rates = {1: [0.3]}                                                       # depth 1 only
    draws = sp._world_batch(150)
    assert len(held) >= 5 and not any(fingerprint([run_steps(t.steps, list(x)) for x in PROBES]) in held for t in draws)
    assert SelfPlay._dead(NS(n=24, k=0), 8, 0.1) and not SelfPlay._dead(NS(n=24, k=6), 8, 0.1)
    assert not SelfPlay._dead(NS(n=8, k=0), 8, 0.1)                             # one group of answers is not a fair chance


def test_a_crash_still_saves_the_adapter_closes_the_server_and_returns_the_records(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_selfplay_script", ROOT / "scripts/run/run_selfplay.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    closed = []

    class Model:
        def save_pretrained(self, path):
            Path(path).mkdir(parents=True, exist_ok=True)
            (Path(path) / "adapter_model.safetensors").write_text("x")

    class SP:
        model, records = Model(), ["round-0"]

        def run(self):
            raise RuntimeError("the vLLM server stopped answering")

    class Server:
        def close(self):
            closed.append(1)

    records, crashed = mod.run_guarded(SP(), Server(), tmp_path)
    assert records == ["round-0"] and crashed == "RuntimeError: the vLLM server stopped answering"
    assert closed == [1] and (tmp_path / "adapter" / "adapter_model.safetensors").exists()
    SP.run = lambda self: ["round-0", "round-1"]
    assert mod.run_guarded(SP(), None, tmp_path)[1] == ""                       # no crash: no reason recorded


def test_every_rollout_group_and_proposal_is_logged_for_zero_gpu_analysis_afterwards(tiny, tmp_path):
    from medha.compounding.selfplay import SelfPlay, arm_config

    model, tok = _load(tiny)
    canned = Canned([REV, SORT, JUNK, "```python\ndef solve(xs):\n    return [x + 3 for x in xs]\n```"], seed=2)
    cfg = arm_config("grpo-anchored", rounds=1, steps=2, g=4, proposals=8, eval_rounds=(), lo=0.0, hi=1.0)
    sp = SelfPlay(model, tok, lambda m: Solver(canned, EX, samples=4, max_tokens=8), TaskGenerator(3), [], [], cfg,
                  log_dir=str(tmp_path), log=lambda *_: None)
    sp.run()
    rows = [json.loads(x) for x in (tmp_path / "rollouts.jsonl").read_text().splitlines()]
    groups = [r for r in rows if "rewards" in r]
    steps = [r for r in rows if "step" in r]
    assert len(steps) == 2 and {r["u"] for r in groups} == {1, 2}
    assert all(len(r["answers"]) == len(r["rewards"]) == 4 for r in groups if r["kind"] != "proposer")
    assert {r["kind"] for r in groups} >= {"world"} and all({"task", "depth", "round"} <= set(r) for r in groups)
    assert all("entropy" in s["step"] and "nonfinite" in s["step"] for s in steps)
    props = [json.loads(x) for x in (tmp_path / "proposals.jsonl").read_text().splitlines()]
    assert len(props) == 8 and all("round" in p and "valid" in p for p in props)
    assert any(p.get("new") and "fp" in p and "code" in p for p in props)


def test_the_census_script_runs_end_to_end_on_a_tiny_model_and_says_starved(tiny, tmp_path):
    funcs = tmp_path / "fns"
    funcs.mkdir()
    for n in (1, 2, 3):
        pairs = [([i, i + n, i + 2], [i + 2, i + n, i]) for i in range(12)]
        (funcs / f"c{n:03d}.json").write_text(json.dumps({"examples": [{"input": str(x), "target": str(y)} for x, y in pairs]}))
    out = tmp_path / "census"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/eval/census.py"), "--model", str(tiny), "--engine", "hf", "--k", "8",
                        "--world-per-depth", "1", "--external", str(funcs), "--max-tokens", "8", "--workers", "2", "--out", str(out)],
                       cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-1200:] + r.stderr[-1200:]
    c = json.loads((out / "census.json").read_text())
    assert c["world_verdict"]["verdict"] == "STARVED" and set(c["world"]) == {str(d) for d in range(1, 11)}
    assert set(c["listfn"]) == {"dev", "test", "all"} and c["listfn"]["all"]["functions"] == 3 and c["listfn"]["dev"]["functions"] == 2
    assert len(c["per_task"]["listfn"]["c001"]["rewards"]) == 8 and "Verdict: STARVED" in (out / "census.md").read_text()
