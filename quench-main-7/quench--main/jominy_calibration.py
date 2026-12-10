import numpy as np
from metallurgy_solver_1d import calculate_pags
from hardness_utils import max_martensite_hrc

# ASTM A255 Grossmann base diameter curve (inches at ASTM grain size G = 7), peaking near 0.80 wt% C
_C_KNOTS = np.array([0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00, 1.10])
_DBASE_G7 = np.array([0.05, 0.09, 0.14, 0.18, 0.215, 0.245, 0.270, 0.290, 0.300, 0.285, 0.265, 0.245])

def calculate_ideal_diameter_DI(comp, astm_G=7.0):
    """Grossmann ideal critical diameter DI (inches, mm) from chemistry and grain size."""
    C = comp.get('C', 0.40)
    Mn = comp.get('Mn', 0.80)
    Si = comp.get('Si', 0.25)
    Cr = comp.get('Cr', 0.0)
    Ni = comp.get('Ni', 0.0)
    Mo = comp.get('Mo', 0.0)

    D_base = float(np.interp(C, _C_KNOTS, _DBASE_G7)) * (1.0 - 0.05 * (astm_G - 7.0))
    D_base = max(D_base, 0.01)

    f_Mn = 1.0 + 3.333 * Mn if Mn <= 1.2 else 1.0 + 3.333 * 1.2 + 5.1 * (Mn - 1.2)
    f_Si = 1.0 + 0.70 * Si
    f_Cr = 1.0 + 2.16 * Cr
    f_Ni = 1.0 + 0.363 * Ni
    f_Mo = 1.0 + 3.00 * Mo

    DI_inch = D_base * f_Mn * f_Si * f_Cr * f_Ni * f_Mo
    return float(DI_inch), float(DI_inch * 25.4)

JOMINY_FIT = {"k": 2.376, "p": 1.449, "n": 1.728, "hrc_fp": 22.0}

def predict_jominy_curve(comp, T_aust_C=850.0, soak_time_min=30.0):
    """Predict the Jominy end-quench curve (HRC vs J-distance in 1/16 in)."""
    C = comp.get('C', 0.40)
    _, astm_G = calculate_pags(T_aust_C, soak_time_min)
    DI_inch, DI_mm = calculate_ideal_diameter_DI(comp, astm_G)

    j_positions = np.array([1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32], dtype=float)
    j_mm = j_positions * 1.5875

    IH = max_martensite_hrc(C)
    lam = JOMINY_FIT["k"] * max(DI_inch, 0.05) ** JOMINY_FIT["p"]
    floor = min(JOMINY_FIT["hrc_fp"], IH)

    drop = 1.0 / (1.0 + ((j_positions - 1.0) / max(lam, 0.3)) ** JOMINY_FIT["n"])
    hrc = floor + (IH - floor) * drop

    return {
        "j_sixteenths": j_positions,
        "j_mm": j_mm,
        "HRC": hrc,
        "DI_inch": DI_inch,
        "DI_mm": DI_mm,
        "IH_HRC": IH,
    }

ASM_BENCHMARKS = {
    "AISI 4140": {
        "comp": {'C': 0.40, 'Mn': 0.85, 'Si': 0.25, 'Cr': 1.00, 'Ni': 0.15, 'Mo': 0.20},
        "T_aust": 845.0,
        "j_pos": np.array([1, 2, 4, 6, 8, 12, 16, 24, 32]),
        "exp_HRC": np.array([57.0, 56.5, 55.0, 52.5, 49.0, 42.0, 37.5, 33.0, 31.0])
    },
    "AISI 4340": {
        "comp": {'C': 0.40, 'Mn': 0.70, 'Si': 0.25, 'Cr': 0.80, 'Ni': 1.80, 'Mo': 0.25},
        "T_aust": 845.0,
        "j_pos": np.array([1, 2, 4, 6, 8, 12, 16, 24, 32]),
        "exp_HRC": np.array([57.5, 57.0, 56.5, 56.0, 55.5, 54.0, 52.0, 48.0, 45.0])
    },
    "AISI 1045": {
        "comp": {'C': 0.45, 'Mn': 0.75, 'Si': 0.22, 'Cr': 0.05, 'Ni': 0.05, 'Mo': 0.01},
        "T_aust": 845.0,
        "j_pos": np.array([1, 2, 4, 6, 8, 12, 16, 24, 32]),
        "exp_HRC": np.array([59.0, 54.0, 34.0, 29.0, 27.0, 25.0, 24.0, 22.0, 21.0])
    }
}

def validate_and_calibrate_grade(grade_name):
    """Compare model predictions against published ASM benchmark points."""
    data = ASM_BENCHMARKS[grade_name]
    res = predict_jominy_curve(data["comp"], T_aust_C=data["T_aust"])
    pred = np.interp(data["j_pos"], res["j_sixteenths"], res["HRC"])
    errors = pred - data["exp_HRC"]
    return {
        "grade": grade_name,
        "DI_inch": res["DI_inch"],
        "DI_mm": res["DI_mm"],
        "RMSE_HRC": float(np.sqrt(np.mean(errors ** 2))),
        "max_abs_error": float(np.max(np.abs(errors))),
        "j_pos": data["j_pos"],
        "exp_HRC": data["exp_HRC"],
        "pred_HRC": pred,
        "residuals": errors,
    }

def validation_summary():
    """Return live per-grade and overall RMSE (HRC) across benchmark grades."""
    rows = [validate_and_calibrate_grade(g) for g in ASM_BENCHMARKS]
    all_err = np.concatenate([r["residuals"] for r in rows])
    return {
        "per_grade": {r["grade"]: r["RMSE_HRC"] for r in rows},
        "overall_rmse": float(np.sqrt(np.mean(all_err ** 2))),
        "max_abs_error": float(np.max(np.abs(all_err))),
        "n_grades": len(rows),
        "n_points": int(all_err.size),
    }
