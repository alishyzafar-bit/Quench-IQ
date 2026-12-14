"""Checks against the supplied benchmark files (their provenance has not been independently verified)."""
import numpy as np
import pandas as pd
import pytest

from hardness_utils import max_martensite_hrc
from industrial_features import calculate_tempered_hardness
from jominy_calibration import predict_jominy_curve
from metallurgy_solver_1d import run_coupled_quench_simulation, predict_radial_hardness
from thermal_solver_1d import recommended_sim_time

BENCH = pd.read_csv("validation_data/jominy_and_bar_benchmarks.csv")
TEMPER = pd.read_csv("validation_data/tempering_curves_measured.csv")


def comp(r):
    r = r._asdict() if hasattr(r, "_asdict") else r
    return {e: r[e + "_wt"] for e in ("C", "Mn", "Si", "Ni", "Cr", "Mo")}


def predict(r):
    if r.test_type == "jominy":
        x = predict_jominy_curve(comp(r), 845.0)
        return float(np.interp(r.j_pos, x["j_sixteenths"], x["HRC"]))
    tt = recommended_sim_time(r.bar_diameter_mm, r.quenchant)
    *_, t, _, T, ph = run_coupled_quench_simulation(
        r.bar_diameter_mm / 2000.0, 845.0, 30.0, 30.0, r.quenchant, 1.0, comp(r), tt,
        dt=max(0.05, tt / 1500.0), n_nodes=31)
    return float(predict_radial_hardness(t, T, ph, comp(r))[0])


@pytest.mark.parametrize("i", TEMPER.index[TEMPER.temper_temp_C > 20])
def test_tempering_within_2_5_hrc(i):
    r = TEMPER.loc[i]
    aq = np.array([max_martensite_hrc(r.C_wt)])
    hrc, _ = calculate_tempered_hardness(aq, {"X_martensite": np.ones(1)}, comp(r), r.temper_temp_C, 1.0)
    assert hrc[0] == pytest.approx(r.target_hrc, abs=2.5)


@pytest.mark.parametrize("kind,mae,rmse", [("jominy", 2.0, 3.2), ("radial_bar_core", 6.3, 7.0)])
def test_error_does_not_regress(kind, mae, rmse):
    e = np.array([predict(r) - r.target_hrc for r in BENCH[BENCH.test_type == kind].itertuples()])
    assert np.abs(e).mean() <= mae and np.sqrt((e ** 2).mean()) <= rmse


@pytest.mark.xfail(strict=True, reason="Known gap: radial solver misses 5 of 7 bar-core ranges")
def test_bar_cores_inside_published_ranges():
    for r in BENCH[BENCH.test_type == "radial_bar_core"].itertuples():
        assert r.min_hrc <= predict(r) <= r.max_hrc


def test_radial_holdout_does_not_regress():
    """Hold-out split, default (uncalibrated) kinetics. A regression guard, not an accuracy target."""
    d = pd.read_csv("validation_data/radial_bar_expanded_24pts.csv")
    err = []
    for r in d[d.split == "test"].itertuples():
        c = comp(r)
        tt = recommended_sim_time(r.bar_diameter_mm, r.quenchant)
        *_, t, _, T, ph = run_coupled_quench_simulation(
            r.bar_diameter_mm / 2000.0, 845.0, 30.0, 30.0, r.quenchant, 1.0, c, tt,
            dt=max(0.05, tt / 1500.0), n_nodes=31)
        node = 0 if r.radial_pos == "center_r0" else 15
        err.append(predict_radial_hardness(t, T, ph, c)[node] - r.target_hrc)
    assert np.mean(np.abs(err)) <= 7.2


def test_tempering_leave_one_out_error_is_bounded():
    """Out-of-sample check: the baseline is refitted with each point left out."""
    from tempering_model import leave_one_out_errors

    e = leave_one_out_errors()
    assert e.size == 15
    assert np.abs(e).mean() <= 1.9
    assert np.abs(e).max() <= 3.8


def test_jominy_leave_one_out_error_is_bounded():
    """Out-of-sample check: k, p and n are refitted with each Jominy point left out."""
    from jominy_calibration import leave_one_out_summary

    s = leave_one_out_summary()
    assert s["n"] == 26
    assert s["mae"] <= 2.4
    assert s["rmse"] <= 3.7
    assert s["worst"] <= 9.8


def test_data_audit_lists_conflicting_bar_conditions():
    """The same nominal quench appears with different targets in the two radial files."""
    from data_audit import audit

    a = audit()
    assert a["n_conflicts"] == 6
    worst = [c for c in a["conflicts"] if c["grade"] == "AISI_1045" and c["diameter_mm"] == 25.0]
    assert len(worst) == 1
    assert sorted(t["target"] for t in worst[0]["targets"]) == [30.0, 47.0]
