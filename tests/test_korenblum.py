"""Problem 68a (Korenblum's constant, upper bound): the float scorer, the exact certifier and the structured family."""
from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from medha.discovery.problems import get
from medha.discovery.problems import korenblum as kb
from medha.discovery.problems import korenblum_family as kf

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "data" / "constructions" / "68a_medha_classical.json"


def test_baseline_scores_one_over_root_two():
    # f = 1, g = z: ||g||^2 / ||f||^2 = 1/2 and |g/f|^2 = r^2 on |z| = r, so c* = sqrt((1 + ETA) / 2)
    p = get("68a")
    s = p.evaluate(p.baseline())
    assert s.valid and s.value == pytest.approx(math.sqrt((1 + kb.ETA) / 2), abs=1e-12)
    assert kb.pair_score([1.0], [0.0, 1.0], eta=0.0) == pytest.approx(math.sqrt(0.5), abs=1e-12)
    # the scale of f and of g does not matter
    assert kb.pair_score([3.0], [0.0, -0.2]) == pytest.approx(s.value, abs=1e-12)


def test_unit_circle_failure_is_invalid():
    # f = z, g = 1: ||f||^2 = 1/2 < 1 = ||g||^2, so f must be scaled up by sqrt 2 > 1 = min |g/f| on |z| = 1
    assert not get("68a").evaluate({"f": [0.0, 1.0], "g": [1.0]}).valid


def test_hand_checkable_certificate_and_its_refusal():
    # f = 1, g = lambda z certifies kappa < c iff 1/c < lambda < sqrt 2
    good = {"c": "7072/10000", "f": [1], "g": [0, "14141/10000"]}
    assert kb.certify(good) == Fraction(7072, 10000)
    with pytest.raises(ValueError, match=r"\(ii\)"):          # lambda c < 1: |f| > |g| on |z| = c
        kb.certify({**good, "c": "7070/10000"})
    with pytest.raises(ValueError, match=r"\(i\)"):           # lambda >= sqrt 2: ||f|| <= ||g||
        kb.certify({**good, "g": [0, "14143/10000"]})


def test_a_zero_of_g_in_the_annulus_is_refused():
    # g = (z - 4/5)(z + 4/5) has zeros in 0.7 < |z| < 1; f is tiny so (ii) holds on both circles
    with pytest.raises(ValueError, match=r"\(i\)|\(iii\)"):
        kb.certify({"c": "7/10", "f": ["1/1000"], "g": ["-16/25", 0, 1]})
    F = [Fraction(1, 1000)]
    G = [Fraction(-16, 25), Fraction(0), Fraction(1)]
    assert kb.circle_positive(F, G, Fraction(1))["ok"] and kb.circle_positive(F, G, Fraction(7, 10))["ok"]
    assert kb.zeros_in_disc([-16, 0, 25]) == 2                # 25 g: both zeros in |z| < 1
    assert kb.zeros_in_disc([-16 * 100, 0, 25 * 49]) == 0     # 25 * 100 g(7z/10): none in |z| < 1


def test_schur_cohn_matches_numpy_roots():
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(200):
        n = int(rng.integers(1, 25))
        a = [int(x) for x in rng.integers(-40, 41, n + 1)]
        a[-1] = a[-1] or 1
        r = np.abs(np.roots(a[::-1]))
        if np.any(np.abs(r - 1) < 1e-6):
            continue
        try:
            z = kb.zeros_in_disc(a)
        except ValueError:
            continue
        assert z == int((r < 1).sum())
        checked += 1
    assert checked > 150
    with pytest.raises(ValueError):
        kb.zeros_in_disc([1, 0, 1])                           # zeros on the circle: singular step


def test_circle_positivity_is_exact_at_the_touching_point():
    # |g|^2 - |f|^2 = |z|^2 - 1/4 on |z| = 1/2 is identically 0: refused; slightly bigger g: accepted
    F = [Fraction(1, 2)]
    assert not kb.circle_positive(F, [Fraction(0), Fraction(1)], Fraction(1, 2))["ok"]
    assert kb.circle_positive(F, [Fraction(0), Fraction(1001, 1000)], Fraction(1, 2))["ok"]
    # a trigonometric polynomial with a deep narrow dip between sample points: 1 + eps - cos(9 theta)-like
    G = [Fraction(1), Fraction(0)] + [Fraction(0)] * 7 + [Fraction(1)]      # 1 + z^9: |g|^2 = 2 + 2 cos 9 theta
    res = kb.circle_positive([Fraction(1, 100)], G, Fraction(1))            # |g| = 0 at theta = pi/9: T < 0 there
    assert not res["ok"]


def test_smooth_surrogate_gradient_and_limit():
    rng = np.random.default_rng(1)
    f, g = kb.rotational([0.41496, 0.7461, 0.20459, 0.02849], [1.0, 0.96498, 0.24462, 0.03052], 10, 1)
    f = np.asarray(f) + 1e-6 * rng.standard_normal(len(f))
    g = np.asarray(g) + 1e-6 * rng.standard_normal(len(g))
    v, gr = kb.smooth_score(f, g, 1e5)
    assert math.isfinite(v) and v < 1
    x = np.concatenate([f, g])
    n = len(f)
    for i in (0, 10, n + 1, n + 11):
        e = 1e-7
        xp, xm = x.copy(), x.copy()
        xp[i] += e
        xm[i] -= e
        num = (kb.smooth_score(xp[:n], xp[n:], 1e5)[0] - kb.smooth_score(xm[:n], xm[n:], 1e5)[0]) / (2 * e)
        assert num == pytest.approx(gr[i], rel=1e-3, abs=1e-6)
    c = kb.pair_score(f, g)
    assert kb.smooth_score(f, g, 1e7)[0] >= c - 1e-9 and kb.smooth_score(f, g, 1e7)[0] == pytest.approx(c, abs=2e-4)


def test_rotational_pair_beats_root_two_and_certifies():
    # the N = 10 rotational structure f = p(z^10), g = z q(z^10) with deg p = deg q = 1 gives kappa < 0.682
    f, g = kb.rotational([0.36432, 0.53816], [1.0, 0.67697], 10, 1)
    v = kb.pair_score(f, g, fine=True)
    assert 0.68 < v < 0.682
    cert = kb.make_certificate(f, g)
    c = kb.certify(cert)
    assert float(c) == pytest.approx(v, abs=1e-6) and c < Fraction(682, 1000)


@pytest.mark.skipif(not RECORD.exists(), reason="no saved classical certificate")
def test_the_saved_classical_certificate_holds():
    d = json.loads(RECORD.read_text())
    c = kb.certify(d)
    assert float(c) == pytest.approx(d["certified_float"], abs=1e-12)
    assert abs(float(c) - kb.WANG_2008) < 1e-7                 # Wang's 0.6778994 to his 7 printed digits
    bigger_f = {**d, "f": [str(Fraction(x) * Fraction(1000001, 1000000)) for x in d["f"]]}
    with pytest.raises(ValueError, match=r"\(ii\)"):
        kb.certify(bigger_f)
    with pytest.raises(ValueError, match=r"\(ii\)"):
        kb.certify({**d, "c": str(c - Fraction(1, 10 ** 7))})


def test_family_seeds_pass_the_frame_and_the_engine_fits_them():
    p = kf.KorenblumFamily68a(evals=600)
    assert get("68as").key == "68as" and get("68a").direction == "min"
    for variant in p.seed_families:
        code = p.seed_program(variant)
        assert p.check_program(code) is None, variant
    ns = {"__name__": "candidate"}
    exec(compile(p.seed_program("rot"), "<c>", "exec"), ns)
    a = ns["search"]({"evals": 600}, 60.0, 3)
    b = ns["search"]({"evals": 600}, 60.0, 3)
    assert a["construction"] == b["construction"]
    s = p.evaluate(a)
    assert s.valid and s.value < 0.70 and abs(s.value - a["stats"]["value"]) < 1e-4
    assert set(a["construction"]) == {"f", "g"} and len(a["construction"]["f"]) == p.n // 2
    assert "lacunary" in p.prompt_block() and "Korenblum" in p.prompt_block()


def test_family_objective_is_finite_and_above_one_for_infeasible_pairs():
    ns = {}
    exec("import math\nimport numpy as np\n" + kf.OBJECTIVE, ns)
    h = np.zeros(8)
    h[1] = 1.0            # f = z
    h[4] = 1.0            # g = 1
    assert 1.0 < ns["objective"](h) < math.inf
    h2 = ns["project"](np.array([2.0, 0, 0, 0, 0, 3.0, 0, 0]))
    assert ns["objective"](h2) == pytest.approx(math.sqrt((1 + kb.ETA) / 2), abs=1e-9)
