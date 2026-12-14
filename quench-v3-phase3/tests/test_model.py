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


def test_jmak_growth_uses_cumulative_normalized_time_at_constant_temperature():
    from metallurgy_solver_1d import _advance_jmak_phase

    state = {"inc": np.zeros(1), "growth": np.zeros(1)}
    n = 1.5
    t50 = 2.0
    b = np.log(2.0) / (t50 ** n)
    x = 0.0

    # First second completes incubation; growth starts on the following step.
    x, dx = _advance_jmak_phase(state, 0, "inc", "growth", x, 1.0, 1.0, 1.0, b, n)
    assert dx == pytest.approx(0.0)
    x, dx = _advance_jmak_phase(state, 0, "inc", "growth", x, 1.0 - x, 1.0, 1.0, b, n)
    expected_after_one_second = 1.0 - np.exp(-np.log(2.0) * (1.0 / t50) ** n)
    assert x == pytest.approx(expected_after_one_second)
    x, dx = _advance_jmak_phase(state, 0, "inc", "growth", x, 1.0 - x, 1.0, 1.0, b, n)
    assert x == pytest.approx(0.5)


def test_jmak_growth_accumulates_temperature_dependent_reduced_time():
    from metallurgy_solver_1d import _advance_jmak_phase

    state = {"inc": np.ones(1), "growth": np.zeros(1)}
    n = 1.5
    x = 0.0
    for t50 in (2.0, 4.0):
        b = np.log(2.0) / (t50 ** n)
        x, _ = _advance_jmak_phase(
            state, 0, "inc", "growth", x, 1.0 - x, 1.0, 1.0, b, n
        )
    expected = 1.0 - np.exp(-np.log(2.0) * (1.0 / 2.0 + 1.0 / 4.0) ** n)
    assert state["growth"][0] == pytest.approx(0.75)
    assert x == pytest.approx(expected)


def test_jmak_growth_only_uses_remainder_of_step_after_incubation():
    from metallurgy_solver_1d import _advance_jmak_phase

    state = {"inc": np.array([0.5]), "growth": np.zeros(1)}
    n = 1.5
    t50 = 2.0
    b = np.log(2.0) / (t50 ** n)
    x, _ = _advance_jmak_phase(state, 0, "inc", "growth", 0.0, 1.0, 1.0, 1.0, b, n)
    assert state["growth"][0] == pytest.approx(0.25)
    assert x == pytest.approx(1.0 - np.exp(-np.log(2.0) * 0.25 ** n))


def test_coupled_solver_time_grid_matches_actual_integration_step(monkeypatch):
    import metallurgy_solver_1d as ms

    used_steps = []

    def identity_step(T, r, dr, dt, radius_m, T_fluid, medium, agitation, rho, cp_latent_boost):
        used_steps.append(dt)
        return T.copy()

    monkeypatch.setattr(ms, "crank_nicolson_step", identity_step)
    result = ms.run_coupled_quench_simulation(
        radius_m=0.01, T_aust_C=850.0, soak_time_min=30.0,
        T_fluid=850.0, medium="oil", agitation=1.0,
        comp={"C": 0.40, "Mn": 0.80}, total_time=1.03, dt=0.2, n_nodes=5,
    )
    time_array = result[3]
    assert time_array[-1] == pytest.approx(1.03)
    assert len(used_steps) == len(time_array) - 1
    assert np.allclose(np.diff(time_array), used_steps[0])
    assert used_steps[0] <= 0.2


def test_reported_hjp_matches_the_model_parameter():
    from industrial_features import calculate_tempered_hardness
    from tempering_model import parameter

    comp = AISI_TOLERANCE_BANDS["AISI 4140"]["nom"]
    aq = np.array([50.0])
    _, hjp = calculate_tempered_hardness(aq, {"X_martensite": np.ones(1)}, comp, 540.0, 2.0)
    assert hjp == pytest.approx(parameter(540.0, 2.0, comp["C"]))


def test_tempered_hardness_of_full_martensite_reproduces_the_model():
    from industrial_features import calculate_tempered_hardness
    from tempering_model import martensite_hrc

    comp = AISI_TOLERANCE_BANDS["AISI 4140"]["nom"]
    aq = np.array([max_martensite_hrc(comp["C"])])
    hrc, _ = calculate_tempered_hardness(aq, {"X_martensite": np.ones(1)}, comp, 540.0, 2.0)
    assert hrc[0] == pytest.approx(martensite_hrc(comp, 540.0, 2.0), abs=0.05)


def test_hv_below_the_rockwell_c_table_is_flagged():
    from hardness_utils import below_hrc_range, hv_to_hrc_with_flag

    assert below_hrc_range(200.0) is True
    assert below_hrc_range(513.0) is False
    assert hv_to_hrc_with_flag(200.0) == (20.0, True)
