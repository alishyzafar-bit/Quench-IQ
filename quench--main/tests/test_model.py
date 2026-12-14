"""Run with: pytest -q (from the repo root)"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import j0, j1

import thermal_solver_1d as ts
from hardness_utils import hv_to_hrc, hrc_to_hv, max_martensite_hrc
from industrial_features import AISI_TOLERANCE_BANDS, calculate_tempered_hardness
from jominy_calibration import (
    calculate_ideal_diameter_DI,
    predict_jominy_curve,
    validation_summary,
)
from metallurgy_solver_1d import (
    run_coupled_quench_simulation,
    predict_radial_hardness,
)

def _run(grade, medium, dia_mm, T_aust=850.0, soak=30.0):
    comp = AISI_TOLERANCE_BANDS[grade]["nom"]
    tt = ts.recommended_sim_time(dia_mm, medium)
    dt = max(0.05, tt / 6000.0)
    _, _, _, t, r, T, ph = run_coupled_quench_simulation(
        radius_m=dia_mm / 2000.0,
        T_aust_C=T_aust,
        soak_time_min=soak,
        T_fluid=30.0,
        medium=medium,
        agitation=1.0,
        comp=comp,
        total_time=tt,
        dt=dt,
        n_nodes=31,
    )
    return t, T, ph, predict_radial_hardness(t, T, ph, comp)

def test_thermal_solver_matches_analytic_cylinder(monkeypatch):
    k0, cp0, rho, h, R = 40.0, 500.0, 7850.0, 1000.0, 0.025
    monkeypatch.setattr(ts, "get_steel_k", lambda T: np.full_like(np.atleast_1d(T), k0, dtype=float))
    monkeypatch.setattr(ts, "get_steel_cp", lambda T: np.full_like(np.atleast_1d(T), cp0, dtype=float))
    monkeypatch.setattr(ts, "get_quenchant_h", lambda T, medium="oil", agitation=1.0: h)

    Bi = h * R / k0
    alpha = k0 / (rho * cp0)
    roots = [
        brentq(lambda x: x * j1(x) - Bi * j0(x), a + 1e-6, a + np.pi - 1e-6)
        for a in [0] + [np.pi * i for i in range(1, 30)]
    ]
    t, r, T = ts.solve_1d_thermal_engine(radius_m=R, T_initial=850.0, T_fluid=30.0, total_time=40.0, dt=0.05)
    for tt in (10, 20, 40):
        theta = sum(2 * Bi / ((x ** 2 + Bi ** 2) * j0(x)) * np.exp(-x ** 2 * alpha * tt / (R ** 2)) for x in roots)
        assert T[int(tt / 0.05), 0] == pytest.approx(30.0 + 820.0 * theta, abs=1.0)

def test_hv_hrc_roundtrip_matches_astm_e140():
    assert hv_to_hrc(513) == pytest.approx(50.0, abs=0.5)
    assert hv_to_hrc(697) == pytest.approx(60.0, abs=0.5)
    assert hv_to_hrc(250) < 25.0
    assert hrc_to_hv(50.0) == pytest.approx(513.0, abs=1.0)

def test_phase_fractions_sum_to_one_and_core_is_cool():
    for g in AISI_TOLERANCE_BANDS:
        t, T, ph, _ = _run(g, "oil", 50)
        total = ph["X_fp"] + ph["X_bainite"] + ph["X_martensite"] + ph["X_retained"]
        assert np.allclose(total, 1.0, atol=1e-6)
        assert T[-1, 0] < 150.0, "simulation window too short: core never finished cooling"

def test_hardness_never_exceeds_martensite_ceiling():
    for g, d in AISI_TOLERANCE_BANDS.items():
        _, _, _, hrc = _run(g, "water", 25)
        assert hrc.max() <= max_martensite_hrc(d["nom"]["C"]) + 1e-9

def test_ideal_diameter_in_handbook_ranges():
    di = {g: calculate_ideal_diameter_DI(d["nom"], 7.0)[0] for g, d in AISI_TOLERANCE_BANDS.items()}
    assert 0.7 < di["AISI 1045"] < 1.3
    assert 3.5 < di["AISI 4140"] < 5.5
    assert 4.5 < di["AISI 4340"] < 7.0

def test_jominy_physical_limits():
    for g, d in AISI_TOLERANCE_BANDS.items():
        res = predict_jominy_curve(d["nom"])
        assert res["HRC"][0] <= max_martensite_hrc(d["nom"]["C"]) + 1e-9
        assert np.all(np.diff(res["HRC"]) <= 1e-9), "Jominy curve must not rise with distance"

def test_jominy_fit_error_is_bounded():
    # Errors against validation_data Jominy points; 1045 is the weak grade. Bounds are set to the measured values plus a
    # margin for numerical drift, not widened to let a regression through.
    v = validation_summary()
    assert v["per_grade"]["AISI 4340"] < 2.0
    assert v["per_grade"]["AISI 1045"] < 5.0
    assert v["per_grade"]["AISI 4140"] < 2.0
    assert v["overall_rmse"] < 5.0


def test_hardenability_controls_the_section_profile():
    # 4140 at 50 mm in oil has DI 5.5 in (~139 mm), so the bar must harden through:
    # core within a few HRC of the surface, and never below 50 HRC as-quenched.
    _, _, ph, hrc = _run("AISI 4140", "oil", 50)
    assert hrc[0] >= 50.0, f"core {hrc[0]:.1f} HRC contradicts DI {ph['DI_inch']:.2f} in"
    assert hrc[-1] - hrc[0] <= 4.0


def test_large_bar_develops_a_real_gradient():
    # 4140 at 150 mm exceeds the oil critical diameter, so a gradient must appear.
    _, _, _, hrc = _run("AISI 4140", "oil", 150)
    assert hrc[-1] - hrc[0] >= 8.0


def test_more_severe_quench_is_not_softer_at_surface():
    _, _, _, oil = _run("AISI 1045", "oil", 25)
    _, _, _, water = _run("AISI 1045", "water", 25)
    assert water[-1] >= oil[-1]

def test_hardenability_ordering():
    _, _, _, h1045 = _run("AISI 1045", "oil", 50)
    _, _, _, h4140 = _run("AISI 4140", "oil", 50)
    assert h4140[0] > h1045[0]

def test_bigger_bar_has_softer_core():
    _, _, _, small = _run("AISI 4140", "oil", 25)
    _, _, _, big = _run("AISI 4140", "oil", 100)
    assert big[0] < small[0]

def test_tempering_softens_monotonically():
    comp = AISI_TOLERANCE_BANDS["AISI 4140"]["nom"]
    _, _, ph, hrc_aq = _run("AISI 4140", "oil", 25)
    hrc_300, _ = calculate_tempered_hardness(hrc_aq, ph, comp, T_temper_C=300.0, time_hours=2.0)
    hrc_540, _ = calculate_tempered_hardness(hrc_aq, ph, comp, T_temper_C=540.0, time_hours=2.0)
    assert hrc_540[-1] < hrc_300[-1] < hrc_aq[-1]

def test_low_temperature_temper_softens_martensite():
    comp = AISI_TOLERANCE_BANDS["AISI 1045"]["nom"]
    _, _, ph, aq = _run("AISI 1045", "water", 25)
    hrc, _ = calculate_tempered_hardness(aq, ph, comp, T_temper_C=200.0, time_hours=1.0)
    assert 0.5 < aq[-1] - hrc[-1] < 8.0  # supplied 1045 data: about 7 HRC


@pytest.mark.parametrize("dia", [125, 150])
def test_time_step_convergence_large_section(dia):
    comp = AISI_TOLERANCE_BANDS["AISI 4140"]["nom"]
    tt = ts.recommended_sim_time(dia, "oil")
    out = []
    for n in (1500, 20000):
        _, _, _, t, _, T, ph = run_coupled_quench_simulation(
            dia / 2000.0, 850.0, 30.0, 30.0, "oil", 1.0, comp, tt, dt=tt / n, n_nodes=31)
        out.append(predict_radial_hardness(t, T, ph, comp))
    assert np.max(np.abs(out[0] - out[1])) < 1.5
