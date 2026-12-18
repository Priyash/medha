"""The RL-science toolkit (medha.rlscience, medha.core.mlx_backend, scripts/run/run_rlscience.py): the pass@k estimator,
the resumable harness, the base-vs-trained verdict, the held-out-composition task split, the MLX GRPO trainer, and the
shared StepReport. Tiny random models only (no download)."""

import dataclasses
import http.server
import itertools
import json
import threading
from fractions import Fraction
from math import comb

import pytest

from medha.core.backends import Completion, LLMBackend
from medha.core.mlx_backend import mlx_available
from medha.core.rl import StepReport
from medha.rlscience import passk as pk
from medha.rlscience.tasksets import SPLITS, _behaviour, build_split, load_split, op_pairs, save_split

needs_mlx = pytest.mark.skipif(not mlx_available(), reason="mlx / mlx-lm not installed")


# ------------------------------------------------------------------ the estimator

def test_pass_at_k_equals_brute_force_enumeration_of_k_subsets():
    for n in range(1, 8):
        for c in range(n + 1):
            for k in range(1, n + 1):
                samples = [1] * c + [0] * (n - c)
                subsets = list(itertools.combinations(range(n), k))
                exact = Fraction(sum(1 for s in subsets if any(samples[i] for i in s)), len(subsets))
                assert pk.pass_at_k(n, c, k) == pytest.approx(float(exact), abs=1e-15), (n, c, k)
    assert pk.pass_at_k(256, 1, 1) == pytest.approx(1 / 256) and pk.pass_at_k(256, 1, 256) == 1.0
    assert pk.pass_at_k(256, 0, 256) == 0.0 and 0 < pk.pass_at_k(256, 3, 16) < 1
    assert pk.pass_at_k(200, 10, 50) == pytest.approx(1 - comb(190, 50) / comb(200, 50), rel=1e-12)
    with pytest.raises(ValueError):
        pk.pass_at_k(4, 1, 5)
    assert pk.k_grid(256) == [1, 2, 4, 8, 16, 32, 64, 128, 256] and pk.k_grid(48) == [1, 2, 4, 8, 16, 32, 48]


# ------------------------------------------------------------------ the task split

def test_the_split_is_deterministic_disjoint_and_holds_out_compositions(tmp_path):
    a, b = build_split(3, n_train=40, n_id=12, n_ood_pair=12, n_ood_depth=12), \
        build_split(3, n_train=40, n_id=12, n_ood_pair=12, n_ood_depth=12)
    assert a.fingerprints() == b.fingerprints() and a.heldout_pairs == b.heldout_pairs
    assert [t.uid for t in a.eval] == [t.uid for t in b.eval]
    other = build_split(4, n_train=40, n_id=12, n_ood_pair=12, n_ood_depth=12)
    assert other.fingerprints()["eval"] != a.fingerprints()["eval"]
    held = set(a.heldout_pairs)
    assert len(held) == 16
    train_fp = {_behaviour(t.steps) for t in a.train}
    eval_fp = [_behaviour(t.steps) for t in a.eval]
    assert not train_fp & set(eval_fp) and len(set(eval_fp)) == len(eval_fp)       # disjoint, no repeats
    assert len({t.uid for t in a.train + a.eval}) == len(a.train) + len(a.eval)
    assert all(not op_pairs(t.steps) & held for t in a.train + a.by_split("id") + a.by_split("ood-depth"))
    assert all(op_pairs(t.steps) & held for t in a.by_split("ood-pair"))
    assert {t.depth for t in a.train} == {1, 2, 3} and {t.depth for t in a.by_split("ood-depth")} == {4, 5}
    assert all(len(a.by_split(s)) == 12 for s in SPLITS)
    for t in a.train + a.eval:                                       # ground truth: the program computes every case
        from medha.tasks.dsl import run_steps
        assert all(run_steps(t.steps, list(x)) == y for x, y in t.examples + t.tests)
    save_split(a, tmp_path / "split.json")
    c = load_split(tmp_path / "split.json")
    assert c.fingerprints() == a.fingerprints() and c.heldout_pairs == a.heldout_pairs


# ------------------------------------------------------------------ the harness, end to end

class Scripted(LLMBackend):
    """Writes the task's reference program for the tasks in `solves` with probability `p`, else a wrong program; reads
    the examples from the prompt to know which task it is. Counts what it was asked for."""
    name = "scripted"

    def __init__(self, tasks, solves, p=0.5, seed=0):
        import random
        self.by_prompt = {pk.task_prompt(t): t for t in tasks}
        self.solves, self.p, self.rng = set(solves), p, random.Random(seed)
        self.asked = 0

    def generate(self, prompt, n, max_tokens, temperature):
        t = self.by_prompt[prompt]
        self.asked += n
        out = []
        for _ in range(n):
            ok = t.uid in self.solves and self.rng.random() < self.p
            code = t.reference_code() if ok else "def solve(xs):\n    return xs\n"
            out.append(Completion(f"```python\n{code}```", 10, 10))
        return out


@pytest.fixture(scope="module")
def small():
    return build_split(0, n_train=4, n_id=2, n_ood_pair=2, n_ood_depth=2)


def test_the_harness_samples_verifies_resumes_and_extends(small, tmp_path):
    tasks = small.eval
    solves = [tasks[0].uid, tasks[3].uid]
    be = Scripted(tasks, solves, p=1.0)
    r1 = pk.PassKRun(be, tasks, 4, "m", cache_dir=tmp_path, per_call=3, prompts_per_call=2, log=lambda *_: None).run()
    by = {r["uid"]: r for r in r1["tasks"]}
    assert all(by[u]["c"] == 4 for u in solves) and sum(r["c"] for r in r1["tasks"]) == 8
    assert r1["curve"]["1"] == pytest.approx(2 / 6) and r1["curve"]["4"] == pytest.approx(2 / 6)
    assert set(r1["by_split"]) == set(SPLITS) and be.asked == 24
    # a torn last line (killed mid-write) is skipped; resuming with a larger n samples only what is missing
    with open(tmp_path / "m" / "samples.jsonl", "a") as f:
        f.write('{"task": "id-s0-0", "texts": ["x"')
    be2 = Scripted(tasks, solves, p=1.0)
    r2 = pk.PassKRun(be2, tasks, 6, "m", cache_dir=tmp_path, per_call=4, log=lambda *_: None).run()
    assert be2.asked == 2 * len(tasks) and r2["run"]["loaded"] == 24 and all(r["n"] == 6 for r in r2["tasks"])
    with pytest.raises(ValueError, match="other settings"):
        pk.PassKRun(be2, tasks, 6, "m", cache_dir=tmp_path, temperature=0.1, log=lambda *_: None).run()
    md = pk.markdown_result(r2)
    assert "| ood-pair |" in md and "k=6" in md


def _result(label, cs, n=64, split="ood-pair"):
    tasks = [{"uid": f"t{i}", "split": split, "depth": 2, "n": n, "c": c, "program": ""} for i, c in enumerate(cs)]
    return {"label": label, "n": n, "k_grid": pk.k_grid(n), "tasks": tasks, **pk.curves(tasks, pk.k_grid(n)),
            "meta": {"temperature": 0.6, "max_tokens": 8}}


def test_the_comparison_tells_sharpening_from_new_skill():
    # sharpening (Yue et al.): the trained model is far more reliable on what the base solves sometimes, and loses coverage
    base = _result("base", [4] * 20 + [1] * 10 + [0] * 10)
    sharp = _result("rl", [40] * 20 + [0] * 10 + [0] * 10)
    cmp = pk.compare(base, sharp)
    v = cmp["parts"]["ood-pair"]["verdict"]
    assert v["label"] == "narrowing" and v["only_base"] == 10 and v["only_trained"] == 0
    assert cmp["parts"]["ood-pair"]["crossover_k"] is not None and cmp["parts"]["ood-pair"]["crossover_k"] > 1
    # new skill: 15 tasks the base never solves in 64 samples are solved by the trained model
    new = _result("rl", [6] * 20 + [1] * 10 + [8] * 10)
    newer = _result("base2", [4] * 20 + [1] * 10 + [0] * 10)
    v2 = pk.compare(newer, new)["parts"]["ood-pair"]["verdict"]
    assert v2["label"].startswith("new skill") and v2["only_trained"] == 10 and v2["sign_p"] < 0.05
    flat = pk.compare(base, _result("same", [4] * 20 + [1] * 10 + [0] * 10))["parts"]["all"]["verdict"]
    assert flat["label"] == "no effect" and flat["crossover_k"] is None
    md = pk.markdown_comparison(cmp)
    assert "narrowing" in md and "| 64 |" in md
    with pytest.raises(ValueError):
        pk.compare(base, _result("x", [1] * 39))


def test_a_comparison_cuts_runs_to_a_common_n(small):
    tasks = small.eval
    a = pk.PassKRun(Scripted(tasks, [tasks[0].uid], p=1.0), tasks, 4, "a", log=lambda *_: None).run()
    b = pk.PassKRun(Scripted(tasks, [tasks[0].uid, tasks[1].uid], p=1.0), tasks, 2, "b", log=lambda *_: None).run()
    cmp = pk.compare(a, b)
    assert cmp["n"] == 2 and cmp["parts"]["all"]["solved_at_n"]["only_trained"] == 1


def test_the_remote_server_falls_back_to_one_completion_at_a_time():
    from medha.rlscience.remote import RemoteServer

    calls = []

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(200 if self.path == "/health" else 404)
            self.end_headers()

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(body)
            if isinstance(body["prompt"], list) or body.get("n", 1) > 1:      # like mlx_lm.server
                self.send_response(400)
                self.end_headers()
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [{"index": 0, "text": body["prompt"][-2:]}]}).encode())

    httpd = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    srv = RemoteServer(f"http://127.0.0.1:{httpd.server_address[1]}/v1", "m", top_p=0.95).start()
    assert srv.complete(["p1", "p2"], 2, 4, 0.6) == [["p1", "p1"], ["p2", "p2"]] and srv.batched is False
    assert all(c["top_p"] == 0.95 for c in calls) and len(calls) == 1 + 4
    httpd.shutdown()


# ------------------------------------------------------------------ trainers (tiny random models)

@needs_mlx
def test_the_mlx_trainer_moves_the_policy_toward_the_rewarded_answer_with_finite_kl(tmp_path):
    from medha.core.mlx_backend import MLXBackend, MLXGRPOTrainer, adapters_off, tiny_model

    model, tok = tiny_model(0)
    tr = MLXGRPOTrainer(model, tok, lr=5e-3, beta=0.1, micro=2)
    sampler = MLXBackend.from_model(tr.model, tok, max_batch=2)
    assert sampler.model is tr.model                                     # on-policy: the same object samples and trains
    prompt = sampler._text("task: reverse")
    good, bad = "return xs[::-1]", "return sorted(xs)"
    base_good = tr.token_logps(prompt, good, base=True)
    assert tr.token_logps(prompt, good) == pytest.approx(base_good, abs=1e-5)    # LoRA B starts at 0: policy = base

    def gap():
        g, b = tr.token_logps(prompt, good), tr.token_logps(prompt, bad)
        return sum(g) / len(g) - sum(b) / len(b)

    before = gap()
    rep = tr.step([(prompt, [good, bad, good, bad], [1.0, 0.0, 1.0, 0.0])])
    assert isinstance(rep, StepReport) and rep.groups == 1 and not rep.nonfinite and rep.kl == pytest.approx(0, abs=1e-6)
    for _ in range(4):
        rep = tr.step([(prompt, [good, bad, good, bad], [1.0, 0.0, 1.0, 0.0])])
    assert gap() > before + 0.1
    assert rep.kl > 0 and rep.kl < 1e3 and rep.entropy > 0 and rep.grad_norm > 0 and rep.tokens > 0
    assert tr.token_logps(prompt, good, base=True) == pytest.approx(base_good, abs=1e-5)     # the reference is untouched
    with adapters_off(tr.model):
        pass
    assert all(m.scale > 0 for _, m in tr.model.named_modules() if hasattr(m, "lora_a"))      # scales restored
    assert tr.step([(prompt, [good, bad], [0.5, 0.5])]).groups == 0                       # no spread, no update
    # the entropic advantage, and the non-finite guard: a NaN advantage skips the update and leaves the weights alone
    ent = MLXGRPOTrainer(*tiny_model(1), lr=1e-3, advantage="entropic")
    assert ent.step([(prompt, [good, bad, bad], [1.0, 0.0, 0.0])]).groups == 1
    now = tr.token_logps(prompt, good)
    tr.advantage = lambda rs: [float("nan")] * len(rs)
    bad_rep = tr.step([(prompt, [good, bad], [1.0, 0.0])])
    assert bad_rep.nonfinite and tr.token_logps(prompt, good) == pytest.approx(now, abs=1e-6)
    # save / load: a fresh trainer with the saved adapter scores exactly as the trained one; the sampler loads it too
    path = tr.save_adapter(tmp_path / "adapter")
    cfg = json.loads((tmp_path / "adapter" / "adapter_config.json").read_text())
    assert cfg["lora_parameters"]["rank"] == 16 and "self_attn.q_proj" in cfg["lora_parameters"]["keys"]
    fresh = MLXGRPOTrainer(*tiny_model(0))
    fresh.load_adapter(path)
    assert fresh.token_logps(prompt, good) == pytest.approx(now, abs=1e-5)
    m2, t2 = tiny_model(0)
    served = MLXBackend.from_model(m2, t2, max_batch=4)
    served.load_adapter(path)
    outs = served.generate("task: reverse", 5, 6, 1.0)
    assert len(outs) == 5 and all(c.output_tokens <= 6 for c in outs)
    assert served.generate_batch(["a", "b"], 2, 3, 0.0)[1][0].prompt_tokens == len(served._text("b"))
    with pytest.raises(ValueError):
        MLXGRPOTrainer(*tiny_model(0), advantage="ppo")


@pytest.fixture(scope="module")
def tiny_torch(tmp_path_factory):
    pytest.importorskip("peft")
    tokenizers = pytest.importorskip("tokenizers")
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    d = tmp_path_factory.mktemp("tiny-rls")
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


@needs_mlx
def test_torch_and_mlx_trainers_return_the_same_step_report(tiny_torch):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from medha.core.mlx_backend import MLXGRPOTrainer, tiny_model
    from medha.core.rl import GRPOTrainer

    groups = [("task\n>>", ["return xs", "return []", "return xs"], [1.0, 0.0, 1.0]), ("q\n>>", ["a", "b"], [0.0, 0.0])]
    t = GRPOTrainer(AutoModelForCausalLM.from_pretrained(tiny_torch), AutoTokenizer.from_pretrained(tiny_torch),
                    lr=1e-3, checkpointing=False).step(groups)
    m = MLXGRPOTrainer(*tiny_model(0), lr=1e-3).step(groups)
    assert type(t) is type(m) is StepReport
    assert [f.name for f in dataclasses.fields(t)] == [f.name for f in dataclasses.fields(m)]
    assert all(type(getattr(t, f.name)) is type(getattr(m, f.name)) for f in dataclasses.fields(t))
    assert (t.groups, t.skipped, t.tokens, t.reward_mean) == (m.groups, m.skipped, m.tokens, m.reward_mean)


# ------------------------------------------------------------------ the script (in this process)

@needs_mlx
def test_the_script_trains_measures_and_compares_on_a_tiny_mlx_model(tmp_path):
    from run_rlscience import main, parser

    from medha.rlscience.rung import ARMS, rung_argv

    rep = main(["train", "--backend", "mlx", "--model", "tiny-mlx", "--steps", "2", "--limit", "2", "--group-size", "2",
                "--batch-tasks", "2", "--max-tokens", "6", "--advantage", "entropic", "--out", str(tmp_path / "tr")])
    assert rep["summary"]["updates"] == 2 and (tmp_path / "tr" / "adapter" / "adapters.safetensors").exists()
    assert (tmp_path / "tr" / "split.json").exists() and len((tmp_path / "tr" / "steps.jsonl").read_text().splitlines()) == 2
    assert json.loads((tmp_path / "tr" / "report.json").read_text())["environment"]["mlx"]
    out = main(["passk", "--backend", "mlx", "--model", "tiny-mlx", "--both", "--adapter", str(tmp_path / "tr" / "adapter"),
                "--n", "2", "--limit", "1", "--max-tokens", "4", "--out", str(tmp_path / "pk")])
    assert set(out["verdicts"]) == {"all", *SPLITS} and (tmp_path / "pk" / "compare.md").exists()
    assert (tmp_path / "pk" / "passk-base.json").exists() and (tmp_path / "pk" / "passk-trained.json").exists()
    with pytest.raises(SystemExit):                       # an MLX adapter is not read by the PEFT stacks
        main(["passk", "--backend", "hf", "--model", "tiny-mlx", "--adapter", str(tmp_path / "tr" / "adapter"),
              "--out", str(tmp_path / "x")])
    # the rung argv is accepted by the script's own parser, for every arm
    for arm in ARMS:
        argv = rung_argv("Qwen/Qwen3-8B", arm, 1)
        assert argv[:3] == ["python", "scripts/run/run_rlscience.py", "pipeline"]
        a = parser().parse_args(argv[2:])
        assert a.arm == arm and a.backend == "torch" and a.rollouts == "vllm" and a.n == 256


@needs_mlx
def test_the_pipeline_runs_its_stages_and_shares_the_base_cache(tmp_path, monkeypatch):
    """Each stage is a subprocess in a real run; here every stage runs in this process (one process, tiny model)."""
    import run_rlscience as rr

    ran, real = [], rr.subprocess.run

    def inline(cmd, *a, **k):
        if not str(cmd[1]).endswith("run_rlscience.py"):          # anything else (platform's uname) runs as usual
            return real(cmd, *a, **k)
        ran.append(cmd[2])
        rr.main(cmd[2:])
        return type("Done", (), {"returncode": 0})()

    monkeypatch.setattr(rr.subprocess, "run", inline)
    common = ["--model", "tiny-mlx", "--backend", "mlx", "--passk-backend", "mlx", "--steps", "1", "--limit", "1",
              "--group-size", "2", "--batch-tasks", "1", "--max-tokens", "4", "--n", "2",
              "--base-cache", str(tmp_path / "base-cache")]
    rep = rr.main(["pipeline", "--arm", "grpo", "--seed", "1", *common, "--out", str(tmp_path / "grpo-s1")])
    assert ran == ["train", "passk"] and set(rep["verdicts"]) == {"all", *SPLITS}
    rep2 = rr.main(["pipeline", "--arm", "entropic", "--seed", "1", *common, "--out", str(tmp_path / "ent-s1")])
    assert rep2["stages"][-1]["returncode"] == 0
    base = json.loads((tmp_path / "ent-s1" / "passk" / "passk-base.json").read_text())
    assert base["run"]["generated"] == 0 and base["run"]["loaded"] == 2 * 3          # the base came from the cache


def test_the_script_trains_with_the_torch_trainer_too(tiny_torch, tmp_path):
    from run_rlscience import main

    rep = main(["train", "--backend", "torch", "--rollouts", "hf", "--model", str(tiny_torch), "--steps", "1",
                "--limit", "1", "--group-size", "2", "--batch-tasks", "1", "--max-tokens", "4",
                "--out", str(tmp_path / "t")])
    assert rep["summary"]["updates"] == 1 and (tmp_path / "t" / "adapter" / "adapter_config.json").exists()
