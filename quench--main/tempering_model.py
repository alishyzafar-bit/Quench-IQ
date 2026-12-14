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
