from pathlib import Path

import numpy as np
import pandas as pd
from metallurgy_solver_1d import calculate_pags
from hardness_utils import max_martensite_hrc, grossmann_di_inch


def calculate_ideal_diameter_DI(comp, astm_G=7.0):
    """Grossmann ideal critical diameter DI (inches, mm) from chemistry and grain size."""
    DI_inch = grossmann_di_inch(comp, astm_G)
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

def _load_benchmarks():
    """Jominy points from validation_data (attributed to SAE J1268 / ASTM A255)."""
    d = pd.read_csv(Path(__file__).parent / "validation_data" / "jominy_and_bar_benchmarks.csv")
    out = {}
    for grade, g in d[d.test_type == "jominy"].groupby("grade", sort=False):
        comp = {e: float(g[e + "_wt"].iloc[0]) for e in ("C", "Mn", "Si", "Cr", "Ni", "Mo")}
        out[grade.replace("_", " ")] = {"comp": comp, "T_aust": 845.0,
                                        "j_pos": g.j_pos.to_numpy(float), "exp_HRC": g.target_hrc.to_numpy(float)}
    return out

ASM_BENCHMARKS = _load_benchmarks()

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


def _jominy_points():
    """(DI, j_position, target, IH) for every benchmark Jominy point."""
    pts = []
    for data in ASM_BENCHMARKS.values():
        comp = data["comp"]
        _, astm_G = calculate_pags(data["T_aust"], 30.0)
        DI_inch, _ = calculate_ideal_diameter_DI(comp, astm_G)
        IH = max_martensite_hrc(comp["C"])
        for j, t in zip(data["j_pos"], data["exp_HRC"]):
            pts.append((float(DI_inch), float(j), float(t), float(IH)))
    return pts


def _curve_from_params(params, DI, j, IH):
    k, p, n = params
    lam = k * max(DI, 0.05) ** p
    floor = min(JOMINY_FIT["hrc_fp"], IH)
    return floor + (IH - floor) / (1.0 + ((j - 1.0) / max(lam, 0.3)) ** n)


def leave_one_out_summary():
    """Refit k, p and n once per left-out Jominy point and score the held-out point.

    JOMINY_FIT is fitted to the same 26 points that the in-sample error is
    reported on, so the in-sample figure is optimistic. This routine gives the
    out-of-sample error for the same model form; hrc_fp stays fixed at its
    shipped value.
    """
    from scipy.optimize import least_squares

    pts = _jominy_points()
    errs = []
    start = [JOMINY_FIT["k"], JOMINY_FIT["p"], JOMINY_FIT["n"]]
    for i in range(len(pts)):
        idx = [k for k in range(len(pts)) if k != i]

        def residuals(params):
            return np.array([
                _curve_from_params(params, pts[k][0], pts[k][1], pts[k][3]) - pts[k][2]
                for k in idx
            ])

        fit = least_squares(residuals, start, bounds=([0.2, 0.2, 0.5], [20.0, 4.0, 6.0]))
        DI, j, target, IH = pts[i]
        errs.append(_curve_from_params(fit.x, DI, j, IH) - target)
    e = np.asarray(errs)
    return {
        "n": int(e.size),
        "mae": float(np.abs(e).mean()),
        "rmse": float(np.sqrt((e ** 2).mean())),
        "worst": float(np.abs(e).max()),
    }
