"""Additive tempered-martensite hardness: carbon baseline + alloy delta-HV (Grange-Baughman form).

The alloy increments are as supplied. The baseline COEF was least-squares fitted to
validation_data/tempering_curves_measured.csv, so agreement with that file is calibration.
"""
from pathlib import Path

import numpy as np
from hardness_utils import hv_to_hrc

P_GRID = [20, 22, 24, 26, 28, 30]
DHV = {"Mn": (2.1, [35, 25, 30, 30, 30, 25]), "Si": (2.2, [65, 60, 30, 30, 30, 30]),
       "Ni": (4.0, [5, 3, 6, 8, 8, 6]), "Cr": (1.2, [50, 55, 55, 55, 55, 55])}
MO_WITH_CR = [20, 45, 80, 110, 120, 105]
MO_NO_CR = [40, 90, 160, 220, 240, 210]
BASELINE = "fitted"  # or "published" (validation_data/plain_carbon_baseline_hv.csv; less accurate here)
COEF = np.array([753.03759, -10.353788, -0.62750965, 0.012495564, 818.85319, -12.072448])


def parameter(T_C, hours, C):
    return (T_C * 1.8 + 491.67) * (21.3 - 5.8 * C + np.log10(hours)) / 1000.0


def alloy_hv(comp, P):
    total = sum(min(comp.get(e, 0.0), top) * np.interp(P, P_GRID, v) for e, (top, v) in DHV.items())
    mo = MO_WITH_CR if comp.get("Cr", 0.0) >= 0.5 else MO_NO_CR
    return total + min(comp.get("Mo", 0.0), 0.35) * np.interp(P, P_GRID, mo)


def basis(P, C):
    return np.array([1.0, P, P ** 2, P ** 3, C - 0.4, (C - 0.4) * P])


def published_hv(P, C):
    B = np.genfromtxt(Path(__file__).parent / "validation_data" / "plain_carbon_baseline_hv.csv", delimiter=",", names=True)
    curve = [np.interp(P, B["P_rankine_1e3"], B[f"C_{n}_hv"]) for n in ("020", "040", "060", "080")]
    return np.interp(C, [0.2, 0.4, 0.6, 0.8], curve)


def martensite_hrc(comp, T_C, hours):
    P = max(parameter(T_C, hours, comp["C"]), 16.0)
    base = published_hv(P, comp["C"]) if BASELINE == "published" else basis(P, comp["C"]) @ COEF
    return hv_to_hrc(base + alloy_hv(comp, P))


def _measured_rows(path=None, only_tempered=True):
    """Read the measured tempering table used for calibration checks."""
    from pathlib import Path as _Path
    import csv as _csv

    if path is None:
        path = _Path(__file__).parent / "validation_data" / "tempering_curves_measured.csv"
    with open(path, newline="") as fh:
        rows = list(_csv.DictReader(fh))
    out = []
    for r in rows:
        T = float(r["temper_temp_C"])
        if only_tempered and T <= 20.0:
            continue
        comp = {e: float(r[e + "_wt"]) for e in ("C", "Mn", "Si", "Ni", "Cr", "Mo")}
        out.append(dict(comp=comp, T=T, hours=float(r["hold_time_hr"]),
                        target=float(r["target_hrc"])))
    return out


def _fit_baseline(rows):
    A, y = [], []
    for r in rows:
        P = max(parameter(r["T"], r["hours"], r["comp"]["C"]), 16.0)
        A.append(basis(P, r["comp"]["C"]))
        y.append(hrc_to_hv_target(r, P))
    return np.linalg.lstsq(np.asarray(A), np.asarray(y), rcond=None)[0]


def hrc_to_hv_target(row, P):
    """Target HV with the alloy increment removed, i.e. the carbon baseline the row implies."""
    from hardness_utils import hrc_to_hv
    return hrc_to_hv(row["target"]) - alloy_hv(row["comp"], P)


def leave_one_out_errors(path=None, only_tempered=True):
    """Leave-one-out errors (HRC) for the fitted carbon baseline.

    The baseline coefficients are refitted once per left-out row using only the
    remaining rows, so the returned residuals are not calibration residuals.
    """
    rows = _measured_rows(path, only_tempered)
    errs = []
    for i in range(len(rows)):
        train = [r for j, r in enumerate(rows) if j != i]
        coef = _fit_baseline(train)
        r = rows[i]
        P = max(parameter(r["T"], r["hours"], r["comp"]["C"]), 16.0)
        pred_hv = basis(P, r["comp"]["C"]) @ coef + alloy_hv(r["comp"], P)
        errs.append(hv_to_hrc(pred_hv) - r["target"])
    return np.asarray(errs)


def in_sample_errors(path=None, only_tempered=True):
    """Residuals with the shipped coefficients (calibration residuals, not validation)."""
    rows = _measured_rows(path, only_tempered)
    errs = []
    for r in rows:
        errs.append(martensite_hrc(r["comp"], r["T"], r["hours"]) - r["target"])
    return np.asarray(errs)
