"""Kaggle-first, Colab-fallback GPU runs: the job script, both runners and the launch order, against stand-ins.
Nothing here touches a real account; the stand-ins record every command so the money guards can be checked."""

import io
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path


from medha.compute import Estimator
from medha.compute.plan import Rung, Step
from retired_rungs import RETIRED, rung
from medha.compute.runners import ColabRunner, KaggleRunner, LaunchPlan, launch
from medha.compute.runners.colab import RATES, clean
from medha.compute.runners.job import render
from medha.compute.runners.kaggle import parse_gpu_hours_left, parse_status

ROOT = Path(__file__).parents[1]


# ---------------------------------------------------------------- the job script, run for real on stand-ins
FAKE_TORCH = '''
__version__ = "0.0-fake"
class _P:
    name = "Tesla T4"
    total_memory = 15_000_000_000
class cuda:
    @staticmethod
    def is_available():
        import os
        return os.environ.get("FAKE_GPU") == "1"
    @staticmethod
    def get_device_properties(i): return _P()
    @staticmethod
    def device_count(): return 2
    @staticmethod
    def get_device_capability(i): return (7, 5)
'''


def _code_tarball(tmp: Path, fail_second: bool = False) -> str:
    """A stand-in repository at GitHub's tarball layout (<repo>-<sha>/...), served as a file:// URL."""
    repo = tmp / "medha-abc123"
    (repo / "scripts").mkdir(parents=True)
    (repo / "results/old").mkdir(parents=True)
    (repo / "results/old/committed.json").write_text("{}")      # already in the repository
    (repo / "scripts/one.py").write_text("import os, json\nos.makedirs('results/x', exist_ok=True)\n"
                                         "json.dump({'ok': 1}, open('results/x/one.json', 'w'))\nprint('one done')\n")
    (repo / "scripts/two.py").write_text(f"import sys\nprint('two running')\nsys.exit({5 if fail_second else 0})\n")
    tgz = tmp / "src.tgz"
    with tarfile.open(tgz, "w:gz") as t:
        t.add(repo, arcname=repo.name)
    return tgz.as_uri()


def _run_job(tmp: Path, platform: str, gpu: bool, fail_second=False, deadline_in=3600, steps=None, budget_s=0.0,
             **render_kw):
    fake = tmp / "fakepkgs"
    (fake / "torch").mkdir(parents=True, exist_ok=True)
    (fake / "torch/__init__.py").write_text(FAKE_TORCH)
    out = tmp / "out"
    steps = steps or [["python", "scripts/one.py"], ["python", "scripts/two.py"]]
    script = render(run_name="run-1", rung="tiny", platform=platform, src=_code_tarball(tmp, fail_second),
                    steps=steps, out=str(out), deadline=time.time() + deadline_in,
                    install=[sys.executable, "-c", "print('installed')"], budget_s=budget_s, **render_kw)
    job = tmp / "job.py"
    job.write_text(script)
    env = {**os.environ, "PYTHONPATH": str(fake), "FAKE_GPU": "1" if gpu else "0"}
    r = subprocess.run([sys.executable, str(job)], capture_output=True, text=True, env=env, timeout=120, check=False)
    status = json.loads((out / "status.json").read_text())
    with tarfile.open(out / "results.tar.gz") as t:
        names = t.getnames()
    return r, status, names


def test_job_runs_every_step_and_packs_results(tmp_path):
    r, status, names = _run_job(tmp_path, "kaggle", gpu=True)
    assert r.returncode == 0 and "MEDHA-DONE" in r.stdout, r.stdout + r.stderr
    assert status["ok"] and status["finished"] and status["gpu"]["name"] == "Tesla T4"
    assert [s["exit"] for s in status["steps"]] == [0, 0]
    assert "results/x/one.json" in names and "logs/step01.log" in names and "status.json" in names
    assert "results/old/committed.json" not in names          # only what the run wrote


def test_job_without_a_gpu_stops_before_installing(tmp_path):
    r, status, _ = _run_job(tmp_path, "kaggle", gpu=False)
    assert r.returncode == 3 and "MEDHA-NO-GPU" in r.stdout      # a Kaggle notebook ends in "error"
    assert status["ok"] is False and status["stage"] == "checking the GPU" and status["steps"] == []


def test_job_failed_step_keeps_earlier_results_and_exits_nonzero_on_kaggle(tmp_path):
    r, status, names = _run_job(tmp_path, "kaggle", gpu=True, fail_second=True)
    assert r.returncode == 3 and "MEDHA-FAILED" in r.stdout
    assert [s["exit"] for s in status["steps"]] == [0, 5] and "results/x/one.json" in names


def test_job_on_colab_never_exits_with_an_error_and_ends_promptly(tmp_path):
    t0 = time.time()
    r, status, _ = _run_job(tmp_path, "colab", gpu=True, fail_second=True)
    assert r.returncode == 0 and "MEDHA-FAILED" in r.stdout and status["ok"] is False
    assert time.time() - t0 < 60          # its give-the-VM-back timers do not hold the process open


def test_job_skips_steps_too_close_to_the_deadline(tmp_path):
    _, status, _ = _run_job(tmp_path, "kaggle", gpu=True, deadline_in=300)   # inside the 600 s margin
    assert all("skipped" in s for s in status["steps"]) and status["ok"] is True and status["skipped"] == 2


def test_job_counts_a_kaggle_budget_from_its_own_start_not_from_the_push(tmp_path):
    """The 7 Dec gate sat in Kaggle's queue for over six hours; its deadline was fixed at the push, so it
    started already past it and skipped its only step. A budget counts from when the job actually starts."""
    _, status, _ = _run_job(tmp_path, "kaggle", gpu=True, deadline_in=-6 * 3600, budget_s=3600)
    assert [s["exit"] for s in status["steps"]] == [0, 0] and status["ok"]


def test_kaggle_launch_gives_the_job_a_budget(tmp_path, monkeypatch):
    import importlib

    L = importlib.import_module("medha.compute.runners.launch")   # the package re-exports a function of that name

    seen = {}
    real = L.render
    monkeypatch.setattr(L, "render", lambda **kw: (seen.setdefault(kw["platform"], kw), real(**kw))[1])
    launch(_plan(tmp_path, order=("kaggle",)), _est(),
           _kaggle(FakeKaggle(output_status={"run_name": "run-1", "finished": True, "ok": True})), None,
           log=lambda *a: None)
    assert seen["kaggle"]["budget_s"] > 0


# ---------------------------------------------------------------- Kaggle
class FakeKaggle:
    def __init__(self, statuses=("queued", "running", "complete"), push="Kernel version 2 successfully pushed.",
                 push_code=0, quota="GPU,10.0h,20.0h", auth_ok=True, output_status=None):
        self.statuses, self.push, self.push_code = list(statuses), push, push_code
        self.quota, self.auth_ok, self.output_status, self.calls = quota, auth_ok, output_status, []

    def run(self, args, timeout=300):
        self.calls.append(args)
        if args[:2] == ["kernels", "list"]:
            return (0, "ref,title\n") if self.auth_ok else (1, "401 Unauthorized")
        if args[:1] == ["quota"]:
            return 0, self.quota
        if args[:2] == ["kernels", "push"]:
            self.pushed = json.loads((Path(args[3]) / "kernel-metadata.json").read_text())
            return self.push_code, self.push
        if args[:2] == ["kernels", "status"]:
            s = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
            return 0, f'{args[2]} has status "KernelWorkerStatus.{s.upper()}"'
        if args[:2] == ["kernels", "output"]:
            if self.output_status is not None:
                dest = Path(args[args.index("-p") + 1]) / "medha-out"
                dest.mkdir(parents=True, exist_ok=True)
                with tarfile.open(dest / "results.tar.gz", "w:gz") as t:
                    data = json.dumps(self.output_status).encode()
                    info = tarfile.TarInfo("status.json")
                    info.size = len(data)
                    t.addfile(info, io.BytesIO(data))
            return 0, "Output file downloaded"
        if args[:2] == ["kernels", "delete"]:
            self.deleted = args[2]
            return 0, "Kernel deleted successfully."
        return 1, "unexpected"


class Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def _kaggle(fake, clock=None):
    clock = clock or Clock()
    return KaggleRunner(fake, "priyash11", poll_s=30, sleep=clock.sleep, clock=clock, log=lambda *a: None)


def test_kaggle_parsers():
    assert parse_status(0, 'u/k has status "KernelWorkerStatus.RUNNING"') == "running"
    assert parse_status(0, 'u/k has status "complete"') == "complete"
    assert parse_status(1, "404 Not Found") == "missing"
    assert parse_gpu_hours_left("Resource,Used,Left\nGPU,12.5h,17.5h\nTPU,0h,20h") == 17.5
    assert parse_gpu_hours_left("nothing") is None


def test_kaggle_ready_checks_sign_in_quota_and_session_length():
    assert not _kaggle(FakeKaggle(auth_ok=False)).ready(1)[0]
    ok, why = _kaggle(FakeKaggle(quota="GPU,29.0h,1.0h")).ready(2)
    assert not ok and "1.0 GPU hours left" in why
    assert not _kaggle(FakeKaggle()).ready(12)[0]                 # longer than one 12 h session
    assert _kaggle(FakeKaggle()).ready(2)[0]


def test_kaggle_push_is_private_gpu_internet_and_names_no_accelerator(tmp_path):
    fake = FakeKaggle()
    o = _kaggle(fake).submit("tiny", "print(1)", 3600, tmp_path)
    assert o.state == "queued" and o.ref == "priyash11/medha-tiny"
    m = fake.pushed
    assert (m["is_private"], m["enable_gpu"], m["enable_internet"], m["kernel_type"]) == ("true", "true", "true", "script")
    push = next(c for c in fake.calls if c[:2] == ["kernels", "push"])
    assert "--accelerator" not in push and push[push.index("-t") + 1] == "3600"


def test_kaggle_refused_push_is_reported(tmp_path):
    fake = FakeKaggle(push="Kernel push error: Maximum batch GPU session count of 2 reached.", push_code=0)
    o = _kaggle(fake).submit("tiny", "print(1)", 3600, tmp_path)
    assert o.state == "refused" and "Maximum batch GPU session" in o.message


def test_kaggle_stale_finished_state_is_not_believed():
    fake = FakeKaggle(statuses=["complete", "queued", "running", "complete"])   # first one is the old version's
    o = _kaggle(fake).watch("priyash11/medha-tiny", ("complete", "error", "cancelled"), 3600)
    assert o.state == "complete" and o.seen[:3] == ["complete", "queued", "running"]


def test_kaggle_collect_rejects_another_runs_output(tmp_path):
    fake = FakeKaggle(output_status={"run_name": "older-run", "finished": True, "ok": True})
    o = _kaggle(fake).collect("priyash11/medha-tiny", tmp_path / "o", "run-1")
    assert o.state == "unknown" and "older-run" in o.message
    fake = FakeKaggle(output_status={"run_name": "run-1", "finished": True, "ok": True})
    assert _kaggle(fake).collect("priyash11/medha-tiny", tmp_path / "p", "run-1").state == "complete"


# ---------------------------------------------------------------- Colab
class FakeColab:
    """Records every command. `grant` maps GPU -> granted?; `foreign` VMs belong to another pipeline."""

    def __init__(self, grant=None, balance=90.0, foreign=(), job_tail="MEDHA-DONE", job_ok=True, late=None,
                 usage_ok=True, listable=True):
        self.grant = grant or {"T4": True, "L4": True}
        self.balance, self.usage_ok, self.listable = balance, usage_ok, listable
        self.vms = [dict(v) for v in foreign]
        self.job_tail, self.job_ok, self.late = job_tail, job_ok, late
        self.calls, self.unassigned, self.stream_deadline, self.n = [], [], None, 0

    def usage(self):
        if not self.usage_ok:
            return None, None
        return self.balance, 0.08

    def assignments(self):
        return [dict(v) for v in self.vms] if self.listable else None

    def unassign(self, endpoint):
        self.unassigned.append(endpoint)
        self.vms = [v for v in self.vms if v["endpoint"] != endpoint]
        return True

    def run(self, args, timeout=600):
        self.calls.append(args)
        if args[0] == "new":
            g = args[args.index("--gpu") + 1]
            if self.grant.get(g):
                self.n += 1
                self.vms.append({"endpoint": f"mine-{self.n}", "accelerator": g, "session": args[2]})
                return 0, "session ready"
            if self.late == g:                       # Colab grants it after the request gave up
                self.vms.append({"endpoint": f"late-{g}", "accelerator": g})
            return 1, "\x1b[31mError: Bad Gateway\x1b[0m"
        if args[0] == "download":
            dest = Path(args[-1])
            with tarfile.open(dest, "w:gz") as t:
                data = json.dumps({"run_name": "run-1", "finished": True, "ok": self.job_ok,
                                   "error": "" if self.job_ok else "a step failed"}).encode()
                info = tarfile.TarInfo("status.json")
                info.size = len(data)
                t.addfile(info, io.BytesIO(data))
            return 0, "downloaded"
        if args[0] == "stop":
            self.balance -= 0.5                       # what the VM cost
            self.vms = [v for v in self.vms if v.get("session") != args[2]]
            return 0, "stopped"
        return 1, "unexpected"

    def stream(self, args, deadline, on_line=None):
        self.calls.append(args)
        self.stream_deadline = deadline
        return 0, f"[medha] step 1/1\n{self.job_tail}"


def _colab(fake, gpus=("T4", "L4"), min_balance=20.0, busy_waits=()):
    return ColabRunner(fake, gpus=gpus, min_balance=min_balance, log=lambda *a: None, busy_waits=busy_waits,
                       sleep=lambda s: None)


def test_colab_ready_guards():
    assert not _colab(FakeColab(usage_ok=False)).ready(3)[0]
    ok, why = _colab(FakeColab(balance=22.0)).ready(3)
    assert not ok and "floor" in why
    ok, why = _colab(FakeColab(foreign=[{"endpoint": "film", "accelerator": "L4"}])).ready(3)
    assert not ok and "another GPU VM" in why
    assert _colab(FakeColab(foreign=[{"endpoint": "film-cpu", "accelerator": "NONE"}])).ready(3)[0]  # CPU VMs are fine
    assert not _colab(FakeColab(listable=False)).ready(3)[0]


def test_colab_run_cheapest_granted_gpu_then_always_stops(tmp_path):
    fake = FakeColab(grant={"T4": False, "L4": True})
    t0 = time.time()
    o = _colab(fake).run("medha-run-1", lambda d: f"# deadline {d}", 3.0, t0 + 5 * 3600, tmp_path)
    assert o.state == "complete" and o.gpu == "L4" and o.units_used == 0.5
    asked = [c[c.index("--gpu") + 1] for c in fake.calls if c[0] == "new"]
    assert asked == ["T4", "L4"] and ["stop", "-s", "medha-run-1"] in fake.calls
    assert fake.stream_deadline <= t0 + 3.0 / RATES["L4"] * 3600 + 61     # cannot outrun the unit cap
    assert not fake.vms


def test_colab_never_touches_another_pipelines_vm(tmp_path):
    film = {"endpoint": "film-l4", "accelerator": "L4"}
    fake = FakeColab(grant={"T4": False, "L4": True}, late="T4")
    fake.vms.append(dict(film))           # appears during the run (Mochizuki started a VM meanwhile)
    _colab(fake).run("medha-run-1", lambda d: "x", 3.0, time.time() + 3600, tmp_path)
    assert "film-l4" not in fake.unassigned and "late-T4" in fake.unassigned
    assert any(v["endpoint"] == "film-l4" for v in fake.vms)


def test_colab_lost_job_keeps_packed_results_and_stops_vm(tmp_path):
    fake = FakeColab(job_tail="connection reset")
    o = _colab(fake).run("medha-run-1", lambda d: "x", 3.0, time.time() + 3600, tmp_path)
    assert o.state == "lost" and o.results is not None and ["stop", "-s", "medha-run-1"] in fake.calls


def test_colab_no_gpu_anywhere_bills_nothing(tmp_path):
    fake = FakeColab(grant={"T4": False, "L4": False})
    o = _colab(fake).run("medha-run-1", lambda d: "x", 3.0, time.time() + 3600, tmp_path)
    assert o.state == "no_gpu" and "Bad Gateway" in o.message and not any(c[0] == "exec" for c in fake.calls)
    assert "\x1b" not in o.message


def test_clean_hides_account_email():
    assert clean("signed in as priyash@example.com \x1b[1mok\x1b[0m") == "signed in as <account> ok"


# ---------------------------------------------------------------- launch order
def _est():
    return Estimator()


# a small discovery step (one model, two generations): cheap on every GPU, so the launch tests are about the launcher
TINY = Rung("tiny", (Step("discovery", "qwen3-4b", (1,), cycles=2, problem="6.2", islands=1, children=2, budget_s=1.0),))


def _plan(tmp_path, r=None, **kw):
    return LaunchPlan(r or TINY, "run-1", "https://codeload.github.com/Priyash/medha/tar.gz/abc",
                      workdir=tmp_path / "w", job_deadline=time.time() + 5 * 3600, **kw)


def test_launch_kaggle_refused_falls_back_to_colab(tmp_path):
    k = _kaggle(FakeKaggle(push="Kernel push error: Maximum batch GPU session count of 2 reached."))
    c = _colab(FakeColab())
    res = launch(_plan(tmp_path), _est(), k, c, log=lambda *a: None)
    assert res["state"] == "complete" and res["backend"] == "colab" and res["gpu"] == "L4"   # vLLM jobs skip Colab's T4
    assert "Maximum batch GPU session" in res["attempts"][0]["result"]


def test_every_job_installs_vllm_and_bitsandbytes_only_when_a_model_is_nf4(tmp_path):
    import base64
    import re

    def pushed_packages(r):
        fk = FakeKaggle(output_status={"run_name": "run-1", "finished": True, "ok": True})
        launch(_plan(tmp_path, r=r, order=("kaggle",)), _est(), _kaggle(fk), None, log=lambda *a: None)
        script = (tmp_path / "w" / "kaggle-push" / "medha_job.py").read_text()
        cfg = json.loads(base64.b64decode(re.search(r'b64decode\("([^"]+)"\)', script).group(1)))
        return cfg["packages"]

    small = pushed_packages(TINY)
    bnb = lambda pkgs: any(x.startswith("bitsandbytes") for x in pkgs)  # noqa: E731
    assert "vllm" in small and not bnb(small)
    arm = pushed_packages(rung("selfplay2-4b-s1-world"))   # the rollout server and the judge, and LoRA training
    assert "vllm" in arm and "peft" in arm
    assert bnb(pushed_packages(rung("discovery2-6.2-qwen3-14b-s1")))   # the 14B base is NF4 on T4s
    disc = pushed_packages(rung("discovery-canary"))            # the agent loop: LangGraph and LangChain over vLLM
    assert "vllm" in disc and "langgraph" in disc and "langchain-openai" in disc


def test_vllm_gets_half_precision_on_a_t4(monkeypatch):
    import torch

    from medha.core.backends import VLLMBackend

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i=0: (7, 5))
    assert VLLMBackend.dtype() == "half"
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i=0: (8, 9))
    assert VLLMBackend.dtype() == "auto"


def test_vllm_context_fits_a_t4_kv_cache(monkeypatch):
    """vLLM refuses to start unless one sequence of max_model_len fits the KV cache. Qwen3-4B's full context
    (40,960 tokens) does not fit next to fp16 weights on a 16 GB T4; the backend's default must."""
    import sys
    import types

    import torch

    from medha.core.backends import VLLMBackend
    from medha.compute import flavor
    from medha.compute.models import MODELS

    seen = {}
    fake = types.ModuleType("vllm")
    fake.LLM = lambda **kw: seen.update(kw) or object()
    monkeypatch.setitem(sys.modules, "vllm", fake)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i=0: (7, 5))
    VLLMBackend("Qwen/Qwen3-4B")
    cap = MODELS["qwen3-4b"].kv_capacity_tokens(flavor("kaggle-t4").mem_gb, seen["gpu_memory_utilization"])
    assert seen["dtype"] == "half" and seen["max_model_len"] <= cap < 40960


def test_vllm_context_and_memory_share_are_fitted_to_the_gpu(monkeypatch):
    """The runtime uses the cost model's rule: a big model on a small GPU gets the roomier share."""
    from unittest import mock

    import torch

    from medha.core.backends import VLLMBackend

    def on(gb, gpus=1):
        props = mock.Mock(total_memory=gb * 1e9)
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i=0: props)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: gpus)

    on(15.6, 2)
    assert VLLMBackend.fit_context("Qwen/Qwen3-4B") == (16384, 0.85, 1)       # Kaggle: one T4 is plenty
    assert VLLMBackend.fit_context("Qwen/Qwen3-8B")[2] == 2                   # 16 GB of fp16 weights: split
    assert VLLMBackend.fit_context("Qwen/Qwen3-8B-AWQ")[2] == 1               # 4-bit fits one
    assert VLLMBackend.fit_context("Qwen/Qwen3-14B-AWQ")[2] == 2              # fits one, but no room to work
    on(23.6)
    ctx, util, tp = VLLMBackend.fit_context("Qwen/Qwen3-8B")                 # L4
    assert util == 0.92 and 8192 <= ctx <= 16384 and tp == 1
    assert VLLMBackend.fit_context("some/unknown-model") == (16384, 0.85, 1)


def test_colab_fallback_for_a_vllm_rung_skips_the_t4(tmp_path):
    fc = FakeColab(grant={"T4": True, "L4": True})
    r14 = Rung("tiny14", (Step("discovery", "qwen3-14b", (1,), cycles=2, problem="6.2", islands=1, children=2, budget_s=1.0),))   # 14B: an L4, not a T4
    res = launch(_plan(tmp_path, r=r14, order=("colab",)), _est(), None, _colab(fc), log=lambda *a: None)
    asked = [c[c.index("--gpu") + 1] for c in fc.calls if c and c[0] == "new"]
    assert res["state"] == "complete" and asked == ["L4"]


def test_launch_kaggle_success_never_touches_colab(tmp_path):
    fk = FakeKaggle(output_status={"run_name": "run-1", "finished": True, "ok": True})
    fc = FakeColab()
    res = launch(_plan(tmp_path), _est(), _kaggle(fk), _colab(fc), log=lambda *a: None)
    assert res["state"] == "complete" and res["backend"] == "kaggle" and fc.calls == []


def test_launch_kaggle_still_running_is_left_alone(tmp_path):
    fk = FakeKaggle(statuses=["queued", "running"])
    fc = FakeColab()
    res = launch(_plan(tmp_path), _est(), _kaggle(fk), _colab(fc), log=lambda *a: None)
    assert res["state"] == "running" and fc.calls == []


def test_launch_kaggle_queued_too_long_does_not_double_run(tmp_path):
    fk = FakeKaggle(statuses=["queued"])
    fc = FakeColab()
    res = launch(_plan(tmp_path), _est(), _kaggle(fk), _colab(fc), log=lambda *a: None)
    assert res["state"] == "queued" and fc.calls == []


def test_launch_withdraws_a_never_started_kaggle_run_then_uses_colab(tmp_path):
    """The owner's policy (8 Dec): see if Kaggle takes the GPU, otherwise Colab. A run Kaggle never starts is
    deleted first, so it cannot start later and do the same work twice."""
    fk = FakeKaggle(statuses=["queued"])
    fc = FakeColab()
    res = launch(_plan(tmp_path, withdraw_queued=True), _est(), _kaggle(fk), _colab(fc), log=lambda *a: None)
    assert fk.deleted == "priyash11/medha-tiny"
    assert res["state"] == "complete" and res["backend"] == "colab" and "withdrawn" in res["attempts"][0]["result"]


def test_launch_without_colab_never_withdraws(tmp_path):
    fk = FakeKaggle(statuses=["queued"])
    res = launch(_plan(tmp_path, order=("kaggle",), withdraw_queued=True), _est(), _kaggle(fk), None,
                 log=lambda *a: None)
    assert res["state"] == "queued" and not hasattr(fk, "deleted")


def test_withdraw_only_touches_medhas_own_unfinished_notebooks():
    k = _kaggle(FakeKaggle(statuses=["queued"]))
    assert k.withdraw("priyash11/medha-gate").state == "cancelled" and k.cli.deleted == "priyash11/medha-gate"
    film = _kaggle(FakeKaggle(statuses=["queued"]))
    assert film.withdraw("priyash11/mochizuki-render").state == "refused" and not hasattr(film.cli, "deleted")
    done = _kaggle(FakeKaggle(statuses=["complete"]))
    out = done.withdraw("priyash11/medha-gate")
    assert out.state == "refused" and "complete" in out.message and not hasattr(done.cli, "deleted")


def test_launch_kaggle_early_failure_falls_back(tmp_path):
    fk = FakeKaggle(statuses=["queued", "running", "error"],
                    output_status={"run_name": "run-1", "finished": True, "ok": False, "error": "no GPU visible"})
    res = launch(_plan(tmp_path), _est(), _kaggle(fk), _colab(FakeColab()), log=lambda *a: None)
    assert res["backend"] == "colab" and "no GPU visible" in res["attempts"][0]["result"]


def test_launch_colab_not_started_when_run_cannot_finish_within_cap(tmp_path):
    fc = FakeColab()
    res = launch(_plan(tmp_path, order=("colab",), max_units=0.05), _est(), None, _colab(fc), log=lambda *a: None)
    assert res["state"] == "failed" and "over the cap" in res["attempts"][0]["result"] and fc.calls == []


def test_launch_skips_kaggle_for_a_rung_too_big_for_a_t4(tmp_path):
    big = Rung("big", (Step("selfplay", "qwen3-14b", (1,), cycles=1, arms=("grpo-world-v2",), sp_rollouts="vllm"),))
    res = launch(_plan(tmp_path, r=big, order=("kaggle",)), _est(), _kaggle(FakeKaggle()), None, log=lambda *a: None)
    assert res["state"] == "failed" and "does not fit a Kaggle T4" in res["attempts"][0]["result"]


def test_launch_without_credentials_says_what_is_missing(tmp_path):
    res = launch(_plan(tmp_path), _est(), None, None, log=lambda *a: None)
    assert [a["backend"] for a in res["attempts"]] == ["kaggle", "colab"]
    assert "KAGGLE_API_TOKEN" in res["attempts"][0]["result"] and "COLAB_ADC_JSON" in res["attempts"][1]["result"]


# ---------------------------------------------------------------- the workflow and the bf16 fix
def test_workflow_withdraw_and_the_kaggle_then_colab_policy_reach_the_script():
    import yaml

    wf = yaml.safe_load((ROOT / ".github/workflows/gpu-run.yml").read_text())
    inputs = wf[True]["workflow_dispatch"]["inputs"] if True in wf else wf["on"]["workflow_dispatch"]["inputs"]
    assert "withdraw" in inputs["action"]["options"] and inputs["withdraw_queued"]["default"] is False
    run = next(s["run"] for s in wf["jobs"]["run"]["steps"] if s.get("name") == "Run")
    assert "--withdraw-queued" in run and "--kaggle-wait" in run and "gpu_run.py withdraw" in run
    import subprocess
    import sys
    for cmd in (["launch", "--withdraw-queued", "--kaggle-wait", "20"], ["withdraw"]):
        out = subprocess.run([sys.executable, str(ROOT / "scripts/infra/gpu_run.py"), cmd[0], "--help"],
                             capture_output=True, text=True)
        assert out.returncode == 0 and all(f in out.stdout for f in cmd[1::2] if f.startswith("--"))


def test_workflow_uses_mochizukis_secret_names_and_always_stops_the_vm():
    import yaml

    wf = yaml.safe_load((ROOT / ".github/workflows/gpu-run.yml").read_text())
    steps = wf["jobs"]["run"]["steps"]
    text = json.dumps(steps)
    for s in ("secrets.KAGGLE_USERNAME", "secrets.KAGGLE_API_TOKEN", "secrets.COLAB_ADC_JSON"):
        assert s in text
    stop = next(s for s in steps if s.get("name", "").startswith("Stop this run's Colab VM"))
    assert stop["if"].startswith("always()") and 'medha-$RUN_NAME' in stop["run"]
    assert "toJSON(secrets)" not in text


def test_t4_gets_fp16_not_emulated_bf16(monkeypatch):
    import torch

    from medha.core import device

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i=0: (7, 5))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: True)   # what torch says on a T4
    assert device.pick_dtype("cuda") == "float16"
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i=0: (8, 9))
    assert device.pick_dtype("cuda") == "bfloat16"


def test_job_stops_cleanly_when_a_capability_gate_was_not_passed(tmp_path):
    """run_cac --require-gate exits 75 when its gate did not say PROCEED: the step and everything after it are
    recorded as skipped, earlier results are kept, and the run is not reported as a failure."""
    steps = [["python", "scripts/one.py"], ["python", "-c", "import sys; sys.exit(75)"], ["python", "scripts/two.py"]]
    r, status, names = _run_job(tmp_path, "kaggle", gpu=True, steps=steps)
    assert r.returncode == 0 and "MEDHA-DONE" in r.stdout, r.stdout + r.stderr
    assert status["ok"] and status["gate_stopped"] and status["skipped"] == 2
    assert status["steps"][0]["exit"] == 0 and "skipped" in status["steps"][1] and "skipped" in status["steps"][2]
    assert "results/x/one.json" in names



def test_thinking_runs_split_over_both_t4s(monkeypatch):
    """9 Dec: the thinking-mode open gate ran on one T4 (the second idle) and Kaggle killed it at the session
    limit (exit 137). One T4 keeps ~22,600 tokens in flight for Qwen3-4B: about 5 reasoning answers at once."""
    from unittest import mock

    import torch

    from medha.core.backends import VLLMBackend
    from medha.compute.models import MODELS

    m = MODELS["qwen3-4b"]
    assert m.vllm_tp(15.6, 2) == 1 and m.vllm_tp(15.6, 2, long_answers=True) == 2
    assert m.vllm_tp(15.6, 1, long_answers=True) == 1                     # nothing to split over
    assert MODELS["qwen3-8b"].vllm_tp(15.6, 2) == 2                       # unchanged where it already split
    assert m.kv_capacity_tokens(15.6, 0.85, 2) > 4 * m.kv_capacity_tokens(15.6, 0.85, 1)
    props = mock.Mock(total_memory=15.6e9)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i=0: props)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert VLLMBackend.fit_context("Qwen/Qwen3-4B")[2] == 1
    assert VLLMBackend.fit_context("Qwen/Qwen3-4B", long_answers=True)[2] == 2


def test_the_cost_model_reproduces_the_killed_thinking_gate():
    """The 9 Dec open thinking gate (1,280 answers of up to 4,096 tokens) had not finished after ~11.3 h of
    generation on one T4, and was priced at 6.2 h. With KV-cache reads per decode step and answers calibrated to
    that run, one T4 is priced past the limit and both T4s well inside it."""
    import dataclasses

    from medha.compute.hardware import flavor
    from medha.compute.models import MODELS
    from medha.compute.timing import SCENARIOS, TimeModel
    from medha.compute.workload import Workload

    # the gate's counted work (profiled 9 Dec; the profile store is in the archive tag): 80 prompts, 16 answers each
    w = Workload(gen_calls=4, gen_prompts=80, gen_seqs=1280, prompt_chars=33206, max_tokens=4096)
    m, two = MODELS["qwen3-4b"], flavor("kaggle-t4")
    one = dataclasses.replace(two, gpus=1)
    tm = TimeModel(SCENARIOS["expected"])
    assert tm.generate_seconds(w, m, one, thinking=True) / 3600 > 11.3
    assert tm.generate_seconds(w, m, two, thinking=True) / 3600 < 6.0
    assert TimeModel(SCENARIOS["pessimistic"]).generate_seconds(w, m, two, thinking=True) / 3600 < 8.0


def test_a_step_past_the_deadline_is_stopped_and_its_partial_results_are_kept(tmp_path):
    """A step still running at the run's own deadline (set before the platform's hard limit) is stopped; what it
    wrote is packed. On 9 Dec Kaggle killed the notebook mid-step instead, and nothing survived."""
    slow = ("import os, json, time\nos.makedirs('results/x', exist_ok=True)\n"
            "json.dump({'depth': 2}, open('results/x/partial.json', 'w'))\nprint('depth 2 done', flush=True)\n"
            "time.sleep(120)\n")
    steps = [["python", "-c", slow], ["python", "scripts/one.py"]]
    t0 = time.time()
    _, status, names = _run_job(tmp_path, "kaggle", gpu=True, steps=steps, budget_s=10, step_margin=1, sync_every=1,
                                stop_margin=2)
    assert time.time() - t0 < 90                                          # stopped, not waited out
    assert status["finished"] and status["ok"] is False and "deadline" in status["error"]
    assert "stopped" in status["steps"][0] and "skipped" in status["steps"][1]
    assert "results/x/partial.json" in names and "logs/step01.log" in names


def test_results_are_saved_while_a_step_is_still_running(tmp_path):
    out = tmp_path / "out"
    check = ("import os, json, time, sys\nos.makedirs('results/x', exist_ok=True)\n"
             "json.dump({'early': 1}, open('results/x/early.json', 'w'))\ntime.sleep(4)\n"
             f"sys.exit(0 if os.path.exists({str(out)!r} + '/results/x/early.json') else 7)\n")
    _, status, names = _run_job(tmp_path, "kaggle", gpu=True, steps=[["python", "-c", check]], sync_every=1)
    assert [s["exit"] for s in status["steps"]] == [0], status            # it saw its own file in the output
    assert status["ok"] and "results/x/early.json" in names


def test_the_workflow_dropdown_is_the_active_study_and_every_other_rung_is_reachable_by_name():
    """One list decides what can be launched: medha.compute.studies.ACTIVE. The gpu-run dropdown is exactly that list plus
    "other", which launches any rung in RUNGS through rung_other. On 14 Dec the hand-written dropdown missed sixteen new
    rungs, and by 15 Dec it held 42 rungs from six finished studies. Every active rung must exist and fit one free Kaggle
    session. docs/RUNS.md must match the list it is generated from."""
    import yaml

    from medha.compute import RUNGS, rung, studies
    from medha.compute.runners.launch import LaunchPlan

    wf = yaml.safe_load((ROOT / ".github/workflows/gpu-run.yml").read_text())
    inputs = wf.get("on", wf.get(True))["workflow_dispatch"]["inputs"]
    assert inputs["rung"]["options"] == studies.names() + ["other"]
    assert inputs["rung"]["default"] in studies.names() and "rung_other" in inputs and len(inputs) <= 10   # GitHub's old cap
    env = wf["jobs"]["run"]["env"]["RUNG"]
    assert "inputs.rung_other" in env and "'other'" in env
    assert len(set(studies.names())) == len(studies.ACTIVE) and set(studies.names()) <= set(RUNGS)
    hours = studies.kaggle_hours()
    over = {n: round(h, 1) for n, h in hours.items() if not h < 11.5}
    assert not over, f"active rungs that do not fit one free session: {over}"
    for n in studies.names():
        LaunchPlan(rung(n), "x", "src")
    doc = (ROOT / "docs/RUNS.md").read_text()      # hours move with calibration: the rows, their order and their text must match
    strip = lambda t: [line.split(" | ")[1:2] + line.split(" | ")[3:] for line in t.splitlines() if line.startswith("| ") and "`" in line]
    assert strip(doc) == strip(studies.markdown(hours)), "regenerate: python -m medha.compute.studies"


def test_auto_collect_picks_only_kaggle_runs_launched_and_not_yet_collected(tmp_path):
    import importlib.util

    import yaml

    spec = importlib.util.spec_from_file_location("auto_collect", ROOT / "scripts/infra/auto_collect.py")
    ac = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ac)

    def run(name, launch, status=False):
        d = tmp_path / "runs" / name
        d.mkdir(parents=True)
        (d / "launch.json").write_text(json.dumps(launch))
        if status:
            (d / "status.json").write_text("{}")

    run("selfplay2-canary-20261214-120000", {"state": "running", "backend": "kaggle"})          # pending
    run("selfplay-canary-20261214-110619", {"state": "complete", "backend": "kaggle"}, True)     # collected
    run("discovery-canary-20261215-130000", {"state": "queued", "backend": "kaggle"})           # pending
    run("selfteach-20261212-113121", {"state": "running", "backend": "colab"})                  # watched by its launch
    run("no-such-rung-20261214-140000", {"state": "running", "backend": "kaggle"})              # never guessed
    assert ac.pending(tmp_path, RETIRED) == [("discovery-canary-20261215-130000", "discovery-canary"),
                                           ("selfplay2-canary-20261214-120000", "selfplay2-canary")]
    wf = yaml.safe_load((ROOT / ".github/workflows/gpu-collect.yml").read_text())
    assert wf["concurrency"]["group"] == "gpu-run"                       # never races gpu-run on gpu-results
    assert "auto_collect.py" in (ROOT / ".github/workflows/gpu-collect.yml").read_text()


# ---------------------------------------------------------------- 14 Dec: the self-play canary on Colab
def _asked(fc):
    return [c[c.index("--gpu") + 1] for c in fc.calls if c and c[0] == "new"]


def test_the_self_play_canary_with_the_old_default_says_why_and_which_gpu_would_fit(tmp_path):
    """The failure of 14 Dec: gpus=T4,L4 and a rung that needs training and a vLLM rollout server on one GPU. Nothing
    fits a T4 or an L4, and the message used to say only 'fits none' -- no reason, no way out."""
    fc = FakeColab(grant={"A100": True})
    res = launch(_plan(tmp_path, r=rung("selfplay2-canary"), order=("colab",)), _est(), None, _colab(fc),
                 log=lambda *a: None)
    msg = res["attempts"][0]["result"]
    assert res["state"] == "failed" and fc.calls == []                    # nothing was started, nothing spent
    assert "fits none of the Colab GPUs asked for" in msg
    assert "T4: skipped" in msg or "T4: does not fit" in msg
    assert "L4: does not fit (qwen3-4b: no room for a vLLM rollout server" in msg
    assert "A100 would fit" in msg and "gpus=T4,L4,A100" in msg and "units" in msg


def test_the_self_play_canary_runs_on_an_a100_when_it_is_in_the_list(tmp_path):
    fc = FakeColab(grant={"A100": True})
    res = launch(_plan(tmp_path, r=rung("selfplay2-canary"), order=("colab",)), _est(), None,
                 _colab(fc, gpus=("T4", "L4", "A100")), log=lambda *a: None)
    # the GPUs that cannot hold the rung are never requested, so no unit is spent waiting on them
    assert _asked(fc) == ["A100"] and res["state"] == "complete" and res["gpu"] == "A100"


def test_a_costlier_gpu_in_the_list_is_used_only_if_it_fits_the_cap_too(tmp_path):
    """The A100 fits the amended 250-update arm but needs ~17 units: with the cap at 3 it must not be started, and
    must not be left in the list as a fallback either (it would be granted and cut off after 3 / 6 of an hour)."""
    big = rung("selfplay2-4b-s1-world")
    fc = FakeColab(grant={"A100": True})
    res = launch(_plan(tmp_path, r=big, order=("colab",), max_units=3), _est(), None,
                 _colab(fc, gpus=("T4", "L4", "A100")), log=lambda *a: None)
    msg = res["attempts"][0]["result"]
    assert res["state"] == "failed" and fc.calls == [] and "over the cap of 3" in msg and "A100" in msg
    fc2 = FakeColab(grant={"A100": True})
    ok = launch(_plan(tmp_path, r=big, order=("colab",), max_units=20), _est(), None,
                _colab(fc2, gpus=("T4", "L4", "A100")), log=lambda *a: None)
    assert ok["state"] == "complete" and _asked(fc2) == ["A100"]


def test_a_gpu_over_the_cap_is_not_a_fallback_for_one_that_was_not_granted(tmp_path):
    """The small discovery step fits an L4 cheaply and an A100 only at 5.4 units an hour: with the L4 refused, the A100 must not be
    asked for (vLLM jobs skip Colab's T4)."""
    fc = FakeColab(grant={"A100": True})                                    # only the A100 would be granted
    res = launch(_plan(tmp_path, order=("colab",), max_units=1.2), _est(), None,
                 _colab(fc, gpus=("T4", "L4", "A100")), log=lambda *a: None)
    # up to 1.0 units on an L4 and 1.6 on an A100: only the L4 is within 1.2. The old code checked the cap for the cheapest GPU
    # alone and would have asked for the A100 too
    assert _asked(fc) == ["L4"] and res["state"] == "failed"


def test_the_workflow_and_script_default_to_a_list_that_includes_the_a100():
    import yaml

    wf = yaml.safe_load((ROOT / ".github/workflows/gpu-run.yml").read_text())
    default = wf.get("on", wf.get(True))["workflow_dispatch"]["inputs"]["gpus"]["default"]
    assert default.split(",") == ["T4", "L4", "A100"]                        # cheapest first
    assert 'default="T4,L4,A100"' in (ROOT / "scripts/infra/gpu_run.py").read_text()


def test_a_transient_502_from_colab_is_retried_before_giving_up(tmp_path):
    """16 Dec: an L4 request failed once with HTTP 502 and the launch gave up at once. A server error now gets
    re-asked (after a pause); a refusal that is not transient still moves straight on."""
    fc = FakeColab(grant={"L4": True})
    real = fc.run
    fails = {"n": 2}

    def flaky(args, timeout=600):
        if args and args[0] == "new" and fails["n"] > 0:
            fails["n"] -= 1
            return 1, "Error: [colab] Backend returned HTTP 502 while allocating L4."
        return real(args, timeout)

    fc.run = flaky
    res = launch(_plan(tmp_path, order=("colab",), max_units=3), _est(), None,
                 _colab(fc, gpus=("T4", "L4"), busy_waits=(1, 1, 1)), log=lambda *a: None)
    assert res["state"] == "complete" and res["gpu"] == "L4" and _asked(fc) == ["L4"]


def test_the_colab_diagnosis_masks_the_account_never_puts_the_token_in_a_url_and_is_a_workflow_action():
    import importlib.util

    import yaml

    spec = importlib.util.spec_from_file_location("colab_diagnose", ROOT / "scripts/infra/colab_diagnose.py")
    d = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(d)
    assert d.mask("silverflash@gmail.com") == "si***h@gmail.com" and d.mask("") == "(none)"
    src = (ROOT / "scripts/infra/colab_diagnose.py").read_text()
    assert "tokeninfo?access_token" not in src and "refresh_token" in src     # excluded from the printed fields
    wf = yaml.safe_load((ROOT / ".github/workflows/gpu-run.yml").read_text())
    assert "diagnose" in wf.get("on", wf.get(True))["workflow_dispatch"]["inputs"]["action"]["options"]
    assert "colab_diagnose.py" in (ROOT / ".github/workflows/gpu-run.yml").read_text()


def test_kaggle_ref_matches_the_slug_kaggle_derives_from_the_title():
    from medha.compute.runners.kaggle import kaggle_slug
    assert kaggle_slug("medha-struct-6.4bs-next-qwen3-32b-awq") == "medha-struct-6-4bs-next-qwen3-32b-awq"
    assert kaggle_slug("medha-search-6.4bp-qwen3-32b-awq-b") == "medha-search-6-4bp-qwen3-32b-awq-b"
    assert kaggle_slug("medha-tiny") == "medha-tiny" and kaggle_slug("Medha--A..B") == "medha-a-b"


def test_kaggle_collect_by_rung_name_takes_that_rungs_latest_run(tmp_path):
    st = {"run_name": "tiny-20261223-072858", "rung": "tiny", "finished": True, "ok": True}
    k = _kaggle(FakeKaggle(output_status=st))
    assert k.collect("priyash11/medha-tiny", tmp_path / "a", "tiny", rung="tiny").state == "complete"
    assert k.collect("priyash11/medha-tiny", tmp_path / "b", "", rung="tiny").state == "complete"
    other = {"run_name": "big-20261223-072858", "rung": "big", "finished": True, "ok": True}
    k = _kaggle(FakeKaggle(output_status=other))
    assert k.collect("priyash11/medha-tiny", tmp_path / "c", "tiny", rung="tiny").state == "unknown"
    k = _kaggle(FakeKaggle(output_status=st))      # an explicit, different run name is still refused
    assert k.collect("priyash11/medha-tiny", tmp_path / "d", "tiny-20261222-000000", rung="tiny").state == "unknown"
