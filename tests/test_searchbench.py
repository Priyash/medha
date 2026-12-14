"""scripts/analysis/searchbench.py: the teacher's decomposition of a task into library symbols, and one tiny bench run."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import searchbench as sb  # noqa: E402

BODIES = {"a": ("sort", "reverse", "dedupe"), "b": ("add(1)", "mul(2)"), "sort": ("sort",), "reverse": ("reverse",),
          "dedupe": ("dedupe",), "add(1)": ("add(1)",), "mul(2)": ("mul(2)",), "square": ("square",)}


def test_decompose_uses_the_fewest_symbols_and_longest_bodies():
    steps = ("add(1)", "mul(2)", "sort", "reverse", "dedupe")
    assert sb.decompose(steps, BODIES) == ("b", "a")
    assert sb.decompose(("square", "square"), BODIES) == ("square", "square")


def test_a_task_cut_inside_a_macro_ends_in_that_macro_when_prefixes_are_allowed():
    steps = ("add(1)", "mul(2)", "sort", "reverse")                  # b, then the first two steps of a
    assert sb.decompose(steps, BODIES) == ("b", "sort", "reverse")
    assert sb.decompose_prefix(steps, BODIES) == ("b", "a")
    assert sb.decompose_prefix(("add(1)", "mul(2)"), BODIES) == ("b",)   # a whole macro is not mistaken for a prefix


def test_a_tiny_bench_run_gives_a_pass_rate_for_every_variant():
    kinds = {"plain": {"cond": True, "topk": 12}, "prefix": {"cond": True, "topk": 12, "prefix": True}}
    rows, secs, nsym = sb.run(0, 6, 18, 1, (300,), kinds)
    assert set(rows) == {("plain", 300), ("prefix", 300)} and nsym > 23
    for v in rows.values():
        assert len(v) >= 6 and all(isinstance(ok, bool) for _, ok, _ in v)


def test_the_primitives_teacher_writes_every_training_program_in_primitives_only(monkeypatch):
    seen = []
    orig = sb.SearchChannel.record

    def spy(self, prog, task):
        seen.append(tuple(prog))
        return orig(self, prog, task)

    monkeypatch.setattr(sb.SearchChannel, "record", spy)
    kinds = {"plain": {"cond": True, "topk": 12}}
    prims = set(sb.PRIMS)
    monkeypatch.setattr(sb, "TEACHER", "primitives")
    sb.run(0, 6, 18, 1, (300,), kinds)
    assert seen and all(n in prims for p in seen for n in p)
    seen.clear()
    monkeypatch.setattr(sb, "TEACHER", "optimal")                   # the default: macros are used when the teacher may
    sb.run(0, 6, 18, 1, (300,), kinds)
    assert any(n not in prims for p in seen for n in p)
