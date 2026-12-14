"""The multi-generation loop (scripts/run/run_selfteach.py), orchestrated on a CPU: the GPU scripts are replaced
by a runner that writes what they would write, so the chain itself is what is tested: worlds continue,
adapters are handed on, corpora grow, the frozen control mirrors the generations, the judge sees everyone."""

import argparse
import importlib.util
import json
from pathlib import Path


from medha.compounding.expert import model_reach, selfteach_verdict

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_selfteach", ROOT / "scripts/run/run_selfteach.py")
st = importlib.util.module_from_spec(spec)
spec.loader.exec_module(st)


def args(tmp_path, **kw):
    a = dict(model="Qwen/Qwen3-4B", preset="kaggle", seed=0, generations=3, first_cycles=20, cycles=10, steps=200,
             tasks=12, k=8, depths=[1, 2, 3], generation_min=80, reserve_min=150, out=str(tmp_path / "st"))
    a.update(kw)
    return argparse.Namespace(**a)


class Fake:
    """Stands in for run_cac.py, run_compile.py and judge_students.py (and the CPU replay)."""

    def __init__(self, fail=()):
        self.calls, self.replays, self.fail = [], [], set(fail)

    def opt(self, argv, flag, n=1):
        i = argv.index(flag)
        return argv[i + 1] if n == 1 else argv[i + 1:i + 1 + n]

    def __call__(self, argv):
        self.calls.append(argv)
        script, out = argv[0], Path(self.opt(argv, "--out"))
        if script in self.fail:
            return 1
        out.mkdir(parents=True, exist_ok=True)
        if script == "scripts/run/run_cac.py":
            (out / "cac__s0.json").write_text("{}")
        elif script == "scripts/run/run_compile.py":
            (out / "next_adapter.txt").write_text(str(out / "adapter"))
        elif script == "scripts/eval/judge_students.py":
            names = ["base"] + [a.split("=")[0] for a in argv[argv.index("--adapters") + 1:argv.index("--corpus")]]
            overall = {"base": 0.1, "g1": 0.5, "g2": 0.6, "g3": 0.7, "frozen": 0.55}
            (out / "judge.json").write_text(json.dumps({"scores": {
                n: {"overall": overall[n], "reach": 1, "by_depth": {"1": 1.0}} for n in names}}))
        return 0

    def replay(self, out, cycles, seed, world_offset=0):
        self.replays.append((Path(out).name, cycles, world_offset))
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / f"cac__s{seed}.json").write_text("{}")


def runs_of(argv):
    i = argv.index("--run")
    j = next(k for k in range(i + 1, len(argv)) if argv[k].startswith("--"))
    return [Path(p).parent.name for p in argv[i + 1:j]]


def test_generations_continue_the_world_and_hand_on_their_students(tmp_path):
    f = Fake()
    s = st.selfteach(args(tmp_path), run=f, replay=f.replay)
    scripts = [c[0].rsplit("/", 1)[-1] for c in f.calls]
    assert scripts == ["run_compile.py", "run_cac.py", "run_compile.py", "run_cac.py", "run_compile.py",
                       "run_compile.py", "judge_students.py"]
    cac2, cac3 = f.calls[1], f.calls[3]
    assert f.opt(cac2, "--world-offset") == "19" and f.opt(cac3, "--world-offset") == "28"   # 20 cycles, then 10
    assert f.opt(cac2, "--adapter").endswith("st/g1/adapter") and f.opt(cac3, "--adapter").endswith("st/g2/adapter")
    assert "--arms" in cac2 and f.opt(cac2, "--arms") == "cac" and f.opt(cac2, "--cycles") == "10"
    assert runs_of(f.calls[0]) == ["g1-replay"]
    assert runs_of(f.calls[2]) == ["g1-replay", "g2-cac"]
    assert runs_of(f.calls[4]) == ["g1-replay", "g2-cac", "g3-cac"]
    assert runs_of(f.calls[5]) == ["g1-replay", "g2-frozen", "g3-frozen"]                    # the control
    assert f.replays == [("g1-replay", 20, 0), ("g2-frozen", 10, 19), ("g3-frozen", 10, 28)]  # same worlds
    judge = f.calls[6]
    assert Path(f.opt(judge, "--world")).parent.name == "g3-cac"
    adapters = judge[judge.index("--adapters") + 1:judge.index("--corpus")]
    assert [a.split("=")[0] for a in adapters] == ["g1", "g2", "g3", "frozen"]
    assert all("--no-eval" in c for c in f.calls if c[0].endswith("run_compile.py"))
    assert s["verdict"]["pass"] and s["verdict"]["monotone"] and s["stopped"] is None
    assert [g["world_reached"] for g in s["generations"]] == [19, 28, 37]
    assert json.loads((tmp_path / "st" / "summary.json").read_text())["verdict"]["pass"]


def test_a_generation_that_does_not_fit_before_the_deadline_is_skipped_but_the_judge_still_runs(tmp_path):
    f = Fake()
    clock = iter([0.0] * 4 + [10_000.0] * 20).__next__   # two reads a generation; generation 3 starts with ~2 h left
    s = st.selfteach(args(tmp_path), run=f, replay=f.replay, clock=clock, deadline=17_000.0)
    assert "generation 3 skipped" in s["stopped"]
    assert runs_of([c for c in f.calls if Path(c[-1]).name == "frozen"][0]) == ["g1-replay", "g2-frozen"]
    judge = f.calls[-1]
    assert judge[0].endswith("judge_students.py") and Path(f.opt(judge, "--world")).parent.name == "g2-cac"


def test_a_failed_run_stops_the_generations_and_the_judge_uses_the_last_completed_world(tmp_path):
    f = Fake(fail={"scripts/run/run_cac.py"})
    s = st.selfteach(args(tmp_path), run=f, replay=f.replay)
    assert "generation 2: the CAC run failed" in s["stopped"]
    assert [c[0].rsplit("/", 1)[-1] for c in f.calls] == ["run_compile.py", "run_cac.py", "judge_students.py"]
    judge = f.calls[-1]
    assert Path(f.opt(judge, "--world")).parent.name == "g1-replay"
    assert judge[judge.index("--adapters") + 1:judge.index("--corpus")][0].startswith("g1=")
    assert not s["verdict"]["pass"]                         # one generation: nothing to compare


def test_the_verdict_needs_growth_and_beating_the_frozen_control():
    sc = lambda **o: {n: {"overall": v, "reach": 0} for n, v in o.items()}
    assert selfteach_verdict(sc(g1=0.5, g2=0.6, g3=0.7, frozen=0.6), ["g1", "g2", "g3"])["pass"]
    v = selfteach_verdict(sc(g1=0.5, g2=0.6, g3=0.7, frozen=0.68), ["g1", "g2", "g3"])
    assert v["growth"] and not v["compounding"] and not v["pass"]
    v = selfteach_verdict(sc(g1=0.5, g2=0.45, g3=0.52, frozen=0.3), ["g1", "g2", "g3"])
    assert not v["growth"] and v["compounding"] and not v["monotone"]


def test_model_reach_is_the_deepest_unbroken_depth():
    assert model_reach({1: 0.9, 2: 0.6, 3: 0.4, 4: 0.8}) == 2
    assert model_reach({"1": 0.4, "2": 0.9}) == 0
    assert model_reach({1: 1.0, 2: 1.0}) == 2


def test_the_judge_scores_every_model_on_the_same_tasks():
    from medha.compounding.backends import NullBackend
    from medha.compounding.dsl import TaskGenerator
    from medha.compounding.expert import judge
    from medha.compounding.sandbox import Executor
    from medha.compounding.solver import Solver

    tasks, made = TaskGenerator(1).batch([1, 1, 2]), []

    def maker(name):
        def make():
            made.append(name)
            return Solver(NullBackend(), Executor(), primitives=True)
        return make

    out = judge([("base", maker("base")), ("g1", maker("g1"))], tasks, 2)
    assert made == ["base", "g1"] and set(out) == {"base", "g1"}
    assert out["g1"]["solved"] == [0, 0, 0] and out["g1"]["reach"] == 0
