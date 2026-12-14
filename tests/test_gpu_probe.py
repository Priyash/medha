"""The Colab/Kaggle GPU probe: credential handling, secret redaction, and the Kaggle flow against a fake CLI."""

import importlib.util
import json
import os
import stat
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("gpu_probe", Path(__file__).parents[1] / "scripts/infra/gpu_probe.py")
gp = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gp)


def test_kaggle_credentials_all_formats(tmp_path):
    a = gp.resolve_kaggle({"KAGGLE_API_TOKEN": "KGAT_abc123"}, tmp_path / "a")
    assert a["method"].startswith("KAGGLE_API_TOKEN") and a["env"] == {"KAGGLE_API_TOKEN": "KGAT_abc123"}
    au = gp.resolve_kaggle({"KAGGLE_API_TOKEN": "KGAT_abc123", "KAGGLE_USERNAME": "priy"}, tmp_path / "au")
    assert au["env"] == {"KAGGLE_API_TOKEN": "KGAT_abc123", "KAGGLE_USERNAME": "priy"}
    b = gp.resolve_kaggle({"KAGGLE_JSON": json.dumps({"username": "priy", "key": "k" * 32})}, tmp_path / "b")
    cfg = tmp_path / "b/.kaggle/kaggle.json"
    assert b["username"] == "priy" and json.loads(cfg.read_text())["key"] == "k" * 32
    assert stat.S_IMODE(cfg.stat().st_mode) == 0o600
    key = "0123456789abcdef" * 2
    c = gp.resolve_kaggle({"KAGGLE_KEY": key, "KAGGLE_USERNAME": "priy"}, tmp_path / "c")
    assert c["env"] == {"KAGGLE_USERNAME": "priy", "KAGGLE_KEY": key}
    assert gp.resolve_kaggle({}, tmp_path / "d")["method"] is None


def test_secrets_found_under_any_name_and_recognised_by_value(tmp_path):
    adc = {"type": "authorized_user", "client_id": "x", "client_secret": "y", "refresh_token": "1//zzz"}
    every = {"github_token": "ghs_x", "HF_TOKEN": "hf_x", "MY_KAGGLE_SECRET": "KGAT_abc",
             "Colab_Login": json.dumps(adc)}
    env = {"SECRETS_JSON": json.dumps(every)}
    assert set(gp.discover(env)) == {"HF_TOKEN", "MY_KAGGLE_SECRET", "Colab_Login"}   # never github_token
    k = gp.resolve_kaggle(env, tmp_path / "k")
    assert k["method"].startswith("MY_KAGGLE_SECRET") and k["env"] == {"KAGGLE_API_TOKEN": "KGAT_abc"}
    c = gp.resolve_colab(env, tmp_path / "c")
    assert c["auth"] == "adc" and c["method"].startswith("Colab_Login")
    assert "HF_TOKEN" not in k["found"] + c["found"]


def test_secrets_named_in_workflow_inputs_are_tried_first(tmp_path):
    adc = {"type": "authorized_user", "client_id": "x", "client_secret": "y", "refresh_token": "1//zzz"}
    env = {"CUSTOM_KAGGLE": "KGAT_custom", "KAGGLE_SECRET_NAME": "KGL", "KAGGLE_API_TOKEN": "KGAT_default",
           "CUSTOM_COLAB": json.dumps(adc), "COLAB_SECRET_NAME": "MY_GOOG"}
    k = gp.resolve_kaggle(env, tmp_path / "k")
    assert k["env"] == {"KAGGLE_API_TOKEN": "KGAT_custom"} and k["method"].startswith("KGL [kaggle input]")
    c = gp.resolve_colab(env, tmp_path / "c")
    assert c["auth"] == "adc" and c["method"].startswith("MY_GOOG [colab input]")
    assert "CUSTOM_KAGGLE" not in gp.cli_env(tmp_path, {}) or os.environ.get("CUSTOM_KAGGLE") is None


def test_workflow_switches_are_never_taken_for_credentials(tmp_path):
    env = {"KAGGLE_PROBE": "true", "COLAB_ALLOCATE": "false", "PROBE_KAGGLE_RUN": "true", "PATH": "/usr/bin"}
    assert gp.discover(env) == {}
    assert gp.resolve_kaggle(env, tmp_path / "k")["method"] is None
    assert gp.resolve_colab(env, tmp_path / "c")["problem"] is None


def test_colab_credentials_and_unusable_ones(tmp_path):
    adc = {"type": "authorized_user", "client_id": "x", "client_secret": "y", "refresh_token": "1//zzz"}
    a = gp.resolve_colab({"COLAB_ADC_JSON": json.dumps(adc)}, tmp_path / "a")
    assert a["auth"] == "adc" and Path(a["env"]["GOOGLE_APPLICATION_CREDENTIALS"]).exists()
    b = gp.resolve_colab({"COLAB_TOKEN_JSON": json.dumps({"refresh_token": "1//r", "token": "t"})}, tmp_path / "b")
    assert b["auth"] == "oauth2" and (tmp_path / "b/.config/colab-cli/token.json").exists()
    assert "expire" in gp.resolve_colab({"COLAB_TOKEN": "ya29.short"}, tmp_path / "c")["problem"]
    sa = gp.resolve_colab({"COLAB_CREDENTIALS": json.dumps({"type": "service_account"})}, tmp_path / "d")
    assert "service-account" in sa["problem"]
    assert gp.resolve_colab({}, tmp_path / "e")["method"] is None


def test_redaction_removes_secrets_and_token_shapes():
    secret = "KGAT_" + "q" * 30
    text = f"token={secret} bearer ya29.a0AfH6SM-xyz refresh 1//0gABCDEFGHIJKLMNOPQRSTUV ok Tesla T4, 15360 MiB"
    out = gp.redact(text, [secret])
    assert secret not in out and "ya29." not in out and "1//0g" not in out
    assert "Tesla T4, 15360 MiB" in out


def test_probe_output_parsing(tmp_path):
    rec = {"cuda": True, "devices": [{"name": "Tesla T4", "mem_gb": 15.8}, {"name": "Tesla T4", "mem_gb": 15.8}]}
    assert gp.parse_probe_text("noise\nMEDHA_PROBE " + json.dumps(rec) + "\nmore") == rec
    log = [{"stream_name": "stdout", "time": 1.0, "data": "MEDHA_PROBE " + json.dumps(rec) + "\n"}]
    (tmp_path / "medha-gpu-probe.log").write_text(json.dumps(log))
    assert gp.read_probe(tmp_path) == rec
    lines = gp._gpu_lines(rec, "")
    assert "Got a GPU" in lines[0] and "Tesla T4 (15.8 GB)" in lines[0]
    assert "No GPU" in gp._gpu_lines({"cuda": False}, "")[0]


FAKE_KAGGLE = r'''#!/usr/bin/env python3
import json, os, sys
args = sys.argv[1:]
state = os.path.join(os.environ["HOME"], "fake_state.json")
if os.environ.get("KAGGLE_API_TOKEN") != "KGAT_good":
    print("401 Unauthorized"); sys.exit(1)
if args[:2] == ["kernels", "list"]:
    print("ref,title,author,lastRunTime,totalVotes")
    print("priy/medha-colab,Medha,priy,2026-12-04,0")
elif args[:2] == ["kernels", "status"]:
    print(f'{args[2]} has status "KernelWorkerStatus.COMPLETE"')
elif args[:2] == ["kernels", "push"]:
    meta = json.load(open(os.path.join(args[3], "kernel-metadata.json")))
    json.dump(meta, open(state, "w"))
    print("Kernel version 1 successfully pushed.")
elif args[:2] == ["kernels", "output"]:
    out = args[args.index("-p") + 1]
    rec = {"cuda": True, "devices": [{"name": "Tesla T4", "mem_gb": 15.8}], "nvidia_smi": "Tesla T4, 15360 MiB"}
    log = [{"stream_name": "stdout", "data": "MEDHA_PROBE " + json.dumps(rec) + "\n"}]
    open(os.path.join(out, "medha-gpu-probe.log"), "w").write(json.dumps(log))
    print("Output file downloaded")
'''


@pytest.fixture
def fake_kaggle(tmp_path, monkeypatch):
    bindir = tmp_path / "bin"
    bindir.mkdir()
    exe = bindir / "kaggle"
    exe.write_text(FAKE_KAGGLE)
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(gp.time, "sleep", lambda s: None)
    return tmp_path


def test_kaggle_section_end_to_end_with_fake_cli(fake_kaggle):
    home = fake_kaggle / "home"
    home.mkdir()
    env = {"KAGGLE_API_TOKEN": "KGAT_good"}
    text = "\n".join(gp.kaggle_section(env, home, ["KGAT_good"], probe=True, username_hint=None, wait_s=60))
    assert "Token accepted" in text and "`priy/medha-colab`: latest run complete" in text
    assert "Got a GPU:** Tesla T4 (15.8 GB)" in text
    meta = json.loads((home / "fake_state.json").read_text())
    assert meta["id"] == "priy/medha-gpu-probe" and meta["is_private"] is True and meta["enable_gpu"] is True
    assert "KGAT_good" not in text


def test_kaggle_section_reports_rejected_token(fake_kaggle):
    home = fake_kaggle / "home"
    home.mkdir()
    text = "\n".join(gp.kaggle_section({"KAGGLE_API_TOKEN": "KGAT_bad"}, home, ["KGAT_bad"], True, None))
    assert "not accepted" in text and "401" in text and "Got a GPU" not in text


def test_workflow_reads_every_name_the_script_knows():
    import yaml

    wf = yaml.safe_load((Path(__file__).parents[1] / ".github/workflows/gpu-probe.yml").read_text())
    env = next(s["env"] for s in wf["jobs"]["probe"]["steps"] if s.get("name") == "Probe")
    for n in gp.KAGGLE_NAMES + gp.KAGGLE_USER_NAMES + gp.COLAB_NAMES:
        assert env[n] == f"${{{{ secrets.{n} }}}}" and env[gp.VAR_PREFIX + n] == f"${{{{ vars.{n} }}}}", n
    assert not any("toJSON(secrets)" in str(v) for v in env.values())   # never all secrets at once


def test_repository_variables_and_fallback_past_unusable_values(tmp_path):
    adc = {"type": "authorized_user", "client_id": "x", "client_secret": "y", "refresh_token": "1//zzz"}
    env = {"VAR__KAGGLE_API_KEY": "KGAT_fromvar", "GOOGLE_API_KEY": "AIzaSyFake", "COLAB_TOKEN": "ya29.old",
           "GCP_CREDENTIALS": json.dumps(adc)}
    k = gp.resolve_kaggle(env, tmp_path / "k")
    assert k["method"].startswith("KAGGLE_API_KEY (variable)") and k["env"] == {"KAGGLE_API_TOKEN": "KGAT_fromvar"}
    c = gp.resolve_colab(env, tmp_path / "c")
    assert c["auth"] == "adc" and c["method"].startswith("GCP_CREDENTIALS")       # skipped the unusable ones
    only_bad = gp.resolve_colab({"GOOGLE_API_KEY": "AIzaSyFake"}, tmp_path / "d")
    assert only_bad["method"] is None and "API key" in only_bad["problem"]
