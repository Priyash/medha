"""The verifier must accept correct code and still refuse escapes.

Until 9 Dec the static check rejected lambda, xs.sort(), xs.reverse(), seen.add(x), print and dict.fromkeys.
That rejected the task generator's own reference solution of every task containing `dedupe` (1, 4, 9 and 8 of
the 20 gate tasks at depths 2-5) and much of what a model writes; Qwen3-4B solved 1 of 519 tasks in the 8 Dec
run. A verifier that rejects correct code is a ceiling of its own, so these tests pin both directions.
"""

import pytest

from medha.compounding.dsl import PRIMITIVES, Step, Task, TaskGenerator, run_steps
from medha.compounding.sandbox import Executor, static_check
from medha.compounding.search_channel import SearchChannel
from medha.compounding.solver import rejection_reason

EX = Executor(timeout=5)
CASES = [[3, 1, 2, 2, 8], [5, 5, 0, 9], [1, 2, 3, 4, 5, 6], [7, 0, 7, 1, 4]]


def task_of(steps) -> Task:
    pairs = [(xs, run_steps(steps, xs)) for xs in CASES]
    return Task("t", tuple(steps), pairs[:2], pairs[2:])


def test_every_primitive_reference_solution_verifies():
    for op, (ks, _) in PRIMITIVES.items():
        for k in ks:
            t = task_of([Step(op, k)])
            v = EX.verify(t.reference_code(), t.examples + t.tests)
            assert v.ok, (op, k, v.reason)


@pytest.mark.parametrize("grammar", ["iid", "growing"])
def test_every_generated_reference_solution_verifies(grammar):
    gen = TaskGenerator(11, grammar=grammar, grammar_seed=3)
    for _ in range(4):
        gen.grow()
    for d in (1, 2, 3, 4, 5, 6):
        for t in gen.batch([d] * 6):
            assert not static_check(t.reference_code()), (t.steps, static_check(t.reference_code()))
    t = next(t for t in (gen.task(3) for _ in range(400)) if any(s.op == "dedupe" for s in t.steps))
    assert EX.verify(t.reference_code(), t.examples + t.tests).ok


def test_search_channel_programs_pass_the_static_check():
    """The symbolic channel renders programs with the DSL's own expressions (dedupe = dict.fromkeys)."""
    ch = SearchChannel()
    assert not static_check(ch.code(("dedupe", "sort", "take(3)")))


IDIOMS = {
    "sort in place": ("def solve(xs):\n    xs.sort()\n    return xs\n", [1, 2, 3, 3]),
    "reverse in place": ("def solve(xs):\n    xs.reverse()\n    return xs\n", None),
    "sorted with lambda key": ("def solve(xs):\n    return sorted(xs, key=lambda x: -x)\n", None),
    "map lambda": ("def solve(xs):\n    return list(map(lambda x: x * 2, xs))\n", None),
    "filter lambda": ("def solve(xs):\n    return list(filter(lambda x: x % 2 == 0, xs))\n", None),
    "dict.fromkeys dedupe": ("def solve(xs):\n    return list(dict.fromkeys(xs))\n", None),
    "seen-set dedupe": (("def solve(xs):\n    seen, out = set(), []\n    for x in xs:\n        if x not in seen:\n"
                         "            seen.add(x)\n            out.append(x)\n    return out\n"), None),
    "remove": ("def solve(xs):\n    ys = list(xs)\n    ys.remove(min(ys))\n    return ys\n", None),
    "print debugging": ("def solve(xs):\n    for x in xs:\n        print(x, 'debug' * 1000)\n    return xs\n", None),
    "isinstance": ("def solve(xs):\n    return [x for x in xs if isinstance(x, int)]\n", None),
    "try/except": (("def solve(xs):\n    try:\n        return [10 // x for x in xs]\n"
                    "    except ZeroDivisionError:\n        return xs\n"), None),
    "local lambda call": ("def solve(xs):\n    f = lambda x: x + 1\n    return [f(x) for x in xs]\n", None),
    "function argument call": (("def apply(fn, xs):\n    return [fn(x) for x in xs]\n\n"
                                "def solve(xs):\n    return apply(abs, xs)\n"), None),
    "type hints": ("def solve(xs: list[int]) -> list[int]:\n    return sorted(xs)\n", None),
}


@pytest.mark.parametrize("name", sorted(IDIOMS))
def test_common_correct_idioms_are_accepted_and_run(name):
    src, _ = IDIOMS[name]
    assert static_check(src) == "", (name, static_check(src))
    out = EX.run(src, [[3, 1, 2, 0]])
    assert out is not None and not isinstance(out[0], dict), (name, out)


def test_print_does_not_corrupt_the_result():
    v = EX.verify(IDIOMS["print debugging"][0], [([1, 2], [1, 2]), ([3], [3])])
    assert v.ok, v


ESCAPES = [
    "import os\ndef solve(xs):\n    return xs",
    "from os import path\ndef solve(xs):\n    return xs",
    "def solve(xs):\n    return open('/etc/passwd').read()",
    "def solve(xs):\n    return xs.__class__.__bases__",
    "def solve(xs):\n    return eval('1')",
    "def solve(xs):\n    exec('x = 1')\n    return xs",
    "def solve(xs):\n    return __builtins__",
    "def solve(xs):\n    return __import__('os')",
    "def solve(xs):\n    return [c for c in ().__class__.__mro__]",
    "def solve(xs):\n    return getattr(xs, 'append')",
    "def solve(xs):\n    return '{0.__class__}'.format(xs)",
    "def solve(xs):\n    return globals()",
    "def solve(xs):\n    return (lambda: 0).__globals__",
    "def solve(xs):\n    g = (x for x in xs)\n    return g.gi_frame.f_globals",
    "class A:\n    pass\ndef solve(xs):\n    return xs",
    "def solve(xs):\n    with xs:\n        return xs",
    "def solve(__builtins__):\n    return 1",
]


@pytest.mark.parametrize("src", ESCAPES)
def test_escapes_are_still_rejected(src):
    assert static_check(src), src


def test_rejection_reasons_aggregate():
    assert rejection_reason(False, "") == "no solve()"
    assert rejection_reason(True, "") == "wrong output"
    assert rejection_reason(True, "syntax error: invalid syntax") == "syntax error"
    assert rejection_reason(True, "call to unknown function: square_list") == "call to unknown function"
    assert rejection_reason(True, "forbidden attribute: format") == "forbidden attribute: format"


def test_primitives_are_helpers_the_llm_may_call_when_on():
    from medha.compounding.backends import ScriptedBackend
    from medha.compounding.library import Library
    from medha.compounding.presets import configure
    from medha.compounding.solver import Solver

    t = task_of([Step("sort"), Step("dedupe"), Step("take", 3)])
    sol = "```python\ndef solve(xs):\n    return take(dedupe(sort(xs)), 3)\n```"
    on = Solver(ScriptedBackend(), EX, primitives=True)
    off = Solver(ScriptedBackend(), EX, primitives=False)
    assert "take(xs, k)" in on.prompt(t, Library()) and "take(xs, k)" not in off.prompt(t, Library())

    class Fixed:
        def __init__(self, text):
            self.text, self.prompt_tokens, self.output_tokens = text, 10, 10
    assert on._judge(t, Library(), [Fixed(sol)]).solved
    assert not off._judge(t, Library(), [Fixed(sol)]).solved
    assert off.rejections["call to unknown function"] == 1
    assert configure("kaggle", all_leads=True, open_ended=True).llm_primitives        # open-ended runs compose
    assert not configure("kaggle").llm_primitives                                      # Stage 1 as pre-registered



def test_the_whole_answer_program_is_judged():
    """Until 10 Dec only solve()'s own lines were verified: a correct answer with a helper function failed."""
    from medha.compounding.library import reasoning_state, solution_source
    from medha.compounding.solver import PRIMITIVE_NAMES, PRIMITIVE_SOURCE

    answer = ("<think>\nfirst try:\n```python\ndef solve(xs):\n    return xs\n```\n</think>\n\n"
              "```python\nfrom typing import List\n\nLIMIT = 4\n\n"
              "def evens(xs: List[int]) -> List[int]:\n    return [x for x in xs if x % 2 == 0]\n\n"
              "def solve(xs: List[int]) -> List[int]:\n    return sorted(evens(xs))[:LIMIT]\n\n"
              "print(solve([1, 2]))\nassert solve([1]) == ['never']\n```")
    cases = [([5, 4, 2, 9, 8, 6, 0], [0, 2, 4, 6]), ([1, 3], [])]
    src = solution_source(answer)
    assert "def evens" in src and "LIMIT = 4" in src and "print" not in src and "assert" not in src
    assert "xs\n" not in src.split("def solve")[1][:20]                 # the draft in <think> is not the answer
    assert EX.verify(src, cases, PRIMITIVE_SOURCE, PRIMITIVE_NAMES).ok
    # the last solve written is the one judged; other imports still reach the sandbox, which refuses them
    two = "```python\ndef solve(xs):\n    return xs\n```\nBetter:\n```python\ndef solve(xs):\n    return sorted(xs)\n```"
    assert "sorted" in solution_source(two)
    assert static_check(solution_source("```python\nimport os\ndef solve(xs):\n    return xs\n```"))
    assert solution_source("<think>a long derivation that never ends") is None
    assert solution_source("no code here") is None
    assert reasoning_state("<think>...") == "cut_off" and reasoning_state("<think>a</think>b") == "closed"


def test_the_solver_counts_a_helper_based_answer_as_solved():
    from medha.compounding.backends import ScriptedBackend
    from medha.compounding.library import Library
    from medha.compounding.solver import Solver

    t = task_of([Step("keep_even"), Step("sort")])
    ok = "```python\ndef evens(xs):\n    return [x for x in xs if x % 2 == 0]\n\ndef solve(xs):\n    return sorted(evens(xs))\n```"

    class Fixed:
        def __init__(self, text):
            self.text, self.prompt_tokens, self.output_tokens = text, 10, 10

    s = Solver(ScriptedBackend(), EX)
    assert s._judge(t, Library(), [Fixed(ok)]).solved
    s._judge(t, Library(), [Fixed("<think>still thinking when the budget ran out")])
    assert s.rejections["reasoning cut off"] == 1
