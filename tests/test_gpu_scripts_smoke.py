"""The GPU scripts end to end on a CPU with a tiny local model (2 layers, a byte tokenizer): run_compile.py's
three paths (judged; the control reusing the base; --no-eval for a generation) and judge_students.py loading and
unloading adapters. Nothing here can learn; it checks that every file a GPU run relies on is written and read."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    pytest.importorskip("peft")
    tokenizers = pytest.importorskip("tokenizers")
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    d = tmp_path_factory.mktemp("tiny")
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


def script(name, *argv):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / name), *map(str, argv)], cwd=ROOT,
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return r.stdout


def test_compile_and_judge_scripts_run_end_to_end(tiny, tmp_path):
    small = ["--model", tiny, "--steps", 2, "--batch", 2, "--tasks", 1, "--k", 1, "--depths", 1, 2,
             "--max-tokens", 8]
    exp, ctl, gen, judge = (tmp_path / n for n in ("exp", "ctl", "g1", "judge"))
    script("run_compile.py", "--replay-cycles", 2, "--seed", 0, "--corpus", "experience", *small, "--out", exp)
    r = json.loads((exp / "report.json").read_text())
    assert (exp / "replay" / "cac__s0.json").exists() and r["corpus"] > 0 and len(r["covered"]) == 2
    assert set(r["timing"]) == {"replay", "base_eval", "distil", "student_eval"} and "solved" in r["base"]
    assert (exp / "next_adapter.txt").exists()

    replay = exp / "replay" / "cac__s0.json"
    script("run_compile.py", "--run", replay, "--base-report", exp / "report.json", "--corpus", "dreams", *small,
           "--out", ctl)
    assert json.loads((ctl / "report.json").read_text())["base_reused"]

    script("run_compile.py", "--run", replay, replay, "--corpus", "experience", "--no-eval", *small, "--out", gen)
    g = json.loads((gen / "report.json").read_text())
    assert g["evaluated"] is False and g["corpus"] == 2 * r["corpus"]          # two records merged
    assert (gen / "adapter" / "adapter_config.json").exists()
    assert (gen / "next_adapter.txt").read_text() == str(gen / "adapter")

    out = script("judge_students.py", "--world", replay, "--model", tiny, "--adapters", f"g1={gen / 'adapter'}",
                 f"again={gen / 'adapter'}", "--corpus", replay, "--tasks", 1, "--k", 1, "--depths", 1, 2,
                 "--max-tokens", 8, "--out", judge)
    j = json.loads((judge / "judge.json").read_text())
    assert list(j["scores"]) == ["base", "g1", "again"] and j["tasks"] == 2 and j["covered"] is not None
    assert "[judge] again" in out
