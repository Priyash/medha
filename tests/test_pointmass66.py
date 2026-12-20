"""6.6s "pointmass" seed families (a point mass at 0 plus a nondecreasing Bernstein density on [b, L]) and the classical
fitter scripts/eval/fit_pointmass_6_6.py."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from medha.discovery.problems import get
from medha.discovery.problems import min_autocorrelation_family as m66

ROOT = Path(__file__).resolve().parents[1]


def _ns(variant: str) -> dict:
    ns = {"__name__": "candidate"}
    exec(compile(get("6.6s").seed_program(variant), "<c>", "exec"), ns)
    return ns


def _fit_script():
    spec = importlib.util.spec_from_file_location("fit_pointmass_6_6", ROOT / "scripts" / "eval" / "fit_pointmass_6_6.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("variant,k", [("pointmass", 14), ("pointmass2", 15)])
def test_pointmass_variants_pass_the_frame_check_and_have_the_documented_parameters(variant, k):
    p = get("6.6s")
    assert variant in m66.SEED_VARIANTS and variant in p.seed_families
    code = p.seed_program(variant)
    assert p.check_program(code) is None
    assert p.program_from_view(p.program_view(code)) == code
    ns = _ns(variant)
    for seed in range(5):
        assert len(ns["init_params"](np.random.default_rng(seed))) == k


@pytest.mark.parametrize("variant", ["pointmass", "pointmass2"])
def test_pointmass_heights_are_a_spike_plus_a_monotone_density_with_exact_cell_averages(variant):
    ns = _ns(variant)
    rng = np.random.default_rng(1)
    for _ in range(5):
        th = np.asarray(ns["init_params"](rng), float) + 0.3 * rng.standard_normal(14 if variant == "pointmass" else 15)
        n = 1250                                                     # m = 1000
        h = ns["family"](th.copy(), n)
        assert h.shape == (n,) and np.all(h >= 0) and np.all(np.isfinite(h))
        b = 0.5 / (1 + math.exp(-th[1]))
        big_l = 1.0 + 0.25 / (1 + math.exp(-th[2]))
        m = 1000
        lo, hi = int(math.ceil(b * m)) + 1, int(big_l * m) - 2
        body = h[lo:hi]
        assert np.all(np.diff(body) >= -1e-9 * body.max())          # nondecreasing on the interior cells
        assert np.all(h[1:int(b * m)] == 0) and np.all(h[int(big_l * m) + 2:] == 0)
        a2 = math.exp(th[-1]) if variant == "pointmass2" else 0.0
        dens = h.sum() / m / (1 + math.exp(th[0]) + a2)              # the density's mass M (b > 1/m: cell 0 is the spike)
        assert h[0] / m == pytest.approx(math.exp(th[0]) * dens, rel=1e-9)


def test_pointmass_heights_move_continuously_with_the_support_end():
    ns = _ns("pointmass")
    th = np.asarray(ns["init_params"](np.random.default_rng(0)), float)
    h0 = ns["family"](th.copy(), 1250)
    th2 = th.copy()
    th2[2] += 1e-6
    h1 = ns["family"](th2, 1250)
    assert 0 < np.abs(h1 - h0).max() < 1e-4 * h0[1:].max()           # cell averages: no jump when L crosses a cell edge


def test_pointmass_fits_beat_the_seed_family_and_certify_exactly():
    p = m66.MinAutocorrelationFamily66(n=500, evals=8000)
    ns = _ns("pointmass")
    out = ns["search"]({"n": 500, "evals": 8000}, 60.0, 3)
    s = p.evaluate(out)
    assert s.valid and s.value > 0.405                               # the simple seed family reaches 0.3388 here
    assert abs(float(p.certify(out)) - s.value) < 1e-12
    assert out["construction"]["steps_per_unit"] == 400


def test_fitter_slp_never_lowers_the_score_and_saves_an_exactly_scored_construction(tmp_path):
    mod = _fit_script()
    ns = mod.namespace("pointmass")
    f = mod.Fitter(ns, 400)
    th = np.asarray(ns["search"]({"n": f.n, "evals": 4000}, 60.0, 0)["params"], float)
    v0 = f.value(th)
    assert v0 == pytest.approx(float(get("6.6").evaluate({"steps_per_unit": 400, "heights": f.h(th).tolist()}).value),
                               abs=1e-12)
    th2, v1 = f.slp(th, iters=15)
    assert v1 >= v0 and v1 == pytest.approx(f.value(th2), abs=1e-15)
    exact = mod.save(ns, th2, 400, tmp_path / "c.json", {"method": "test"})
    assert exact == pytest.approx(v1, abs=1e-12)


def test_refine_uses_fft_lags_and_gradients_equal_to_lbfgs_6_6_and_never_lowers_the_start():
    spec = importlib.util.spec_from_file_location("lb_ref", ROOT / "scripts" / "eval" / "lbfgs_6_6.py")
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)                                   # an unpatched copy
    spec = importlib.util.spec_from_file_location("refine_pm", ROOT / "scripts" / "eval" / "refine_pointmass_6_6.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rng = np.random.default_rng(4)
    x = rng.random(130) + 0.1
    x[0] = 6.0                                                     # a point-mass cell
    for beta in (50.0, 3e4):
        f0, g0, lo0 = ref.fg(x, 100, beta)
        f1, g1, lo1 = mod.fg_fft(x, 100, beta)
        assert f1 == pytest.approx(f0, abs=1e-12) and lo1 == pytest.approx(lo0, abs=1e-12)
        assert np.abs(g1 - g0).max() <= 1e-9 * np.abs(g0).max()
    a0 = mod.heights_at("pointmass", 10, _ns("pointmass")["init_params"](np.random.default_rng(0)), 200)
    a, r = mod.refine(a0, 200, 2.0, log=lambda s: None)
    assert r >= ref.ratio(a0, 200) - 1e-15 and r == pytest.approx(ref.ratio(a, 200), abs=1e-12)
