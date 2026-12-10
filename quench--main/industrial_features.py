import numpy as np
from datetime import datetime
from thermal_solver_1d import recommended_sim_time
from metallurgy_solver_1d import (
    run_coupled_quench_simulation,
    predict_radial_hardness,
)
from jominy_calibration import calculate_ideal_diameter_DI
from hardness_utils import hrc_to_hv, hv_to_hrc

INDUSTRIAL_PRESETS = {
    "Custom (Use Sliders Below)": None,
    "Automotive Gear (AISI 4140 | 50 mm | Oil | Temper 540°C)": {
        "grade": "AISI 4140",
        "dia_mm": 50.0,
        "T_aust": 850.0,
        "soak_min": 30.0,
        "medium": "oil",
        "agitation": 1.2,
        "T_fluid": 50.0,
        "apply_temper": True,
        "T_temper": 540.0,
        "t_temper": 2.0,
    },
    "Heavy Aerospace Shaft (AISI 4340 | 100 mm | Oil | Temper 500°C)": {
        "grade": "AISI 4340",
        "dia_mm": 100.0,
        "T_aust": 845.0,
        "soak_min": 45.0,
        "medium": "oil",
        "agitation": 1.1,
        "T_fluid": 40.0,
        "apply_temper": True,
        "T_temper": 500.0,
        "t_temper": 2.0,
    },
    "High-Wear Axle (AISI 1045 | 40 mm | Water | Temper 200°C)": {
        "grade": "AISI 1045",
        "dia_mm": 40.0,
        "T_aust": 845.0,
        "soak_min": 25.0,
        "medium": "water",
        "agitation": 1.3,
        "T_fluid": 25.0,
        "apply_temper": True,
        "T_temper": 200.0,
        "t_temper": 1.0,
    },
    "Quench-Crack Hazard Demo (AISI 4340 | 60 mm | Cold Water | As-Quenched)": {
        "grade": "AISI 4340",
        "dia_mm": 60.0,
        "T_aust": 860.0,
        "soak_min": 30.0,
        "medium": "water",
        "agitation": 1.5,
        "T_fluid": 20.0,
        "apply_temper": False,
        "T_temper": 520.0,
        "t_temper": 2.0,
    },
}

AISI_TOLERANCE_BANDS = {
    "AISI 4140": {
        "min": {'C': 0.38, 'Mn': 0.75, 'Si': 0.15, 'Cr': 0.80, 'Ni': 0.00, 'Mo': 0.15},
        "nom": {'C': 0.40, 'Mn': 0.85, 'Si': 0.25, 'Cr': 1.00, 'Ni': 0.15, 'Mo': 0.20},
        "max": {'C': 0.43, 'Mn': 1.00, 'Si': 0.35, 'Cr': 1.10, 'Ni': 0.25, 'Mo': 0.25}
    },
    "AISI 4340": {
        "min": {'C': 0.38, 'Mn': 0.60, 'Si': 0.15, 'Cr': 0.70, 'Ni': 1.65, 'Mo': 0.20},
        "nom": {'C': 0.40, 'Mn': 0.70, 'Si': 0.25, 'Cr': 0.80, 'Ni': 1.80, 'Mo': 0.25},
        "max": {'C': 0.43, 'Mn': 0.80, 'Si': 0.35, 'Cr': 0.90, 'Ni': 2.00, 'Mo': 0.30}
    },
    "AISI 1045": {
        "min": {'C': 0.43, 'Mn': 0.60, 'Si': 0.15, 'Cr': 0.00, 'Ni': 0.00, 'Mo': 0.00},
        "nom": {'C': 0.45, 'Mn': 0.75, 'Si': 0.22, 'Cr': 0.05, 'Ni': 0.05, 'Mo': 0.01},
        "max": {'C': 0.50, 'Mn': 0.90, 'Si': 0.30, 'Cr': 0.15, 'Ni': 0.15, 'Mo': 0.05}
    }
}

def check_calibration_envelope(comp, dia_mm):
    """Check whether composition and diameter fall within the calibrated screening envelope."""
    warnings = []
    C = comp.get('C', 0.40)
    if C < 0.30 or C > 0.55:
        warnings.append(f"Carbon ({C:.2f} wt%) is outside the calibrated medium-carbon range (0.35–0.50 wt%).")
    if comp.get('Cr', 0.0) > 1.30 or comp.get('Ni', 0.0) > 2.20 or comp.get('Mo', 0.0) > 0.35:
        warnings.append("Alloying content exceeds the 1045/4140/4340 calibration envelope; extrapolation error may be high.")
    if dia_mm < 15.0 or dia_mm > 125.0:
        warnings.append(f"Section diameter ({dia_mm:.0f} mm) is outside the primary 15–125 mm validation range.")
    return warnings

def calculate_tempered_hardness(as_quenched_HRC, phase_results, comp, T_temper_C=500.0, time_hours=1.0):
    """Estimate tempered hardness using Hollomon-Jaffe parameter and HV constituent mixing."""
    if T_temper_C <= 100.0 or time_hours <= 0.0:
        return as_quenched_HRC.copy(), 0.0

    C = comp.get('C', 0.40)
    Cr = comp.get('Cr', 0.0)
    Mo = comp.get('Mo', 0.0)
    Si = comp.get('Si', 0.25)

    C_hj = 20.0 - 2.5 * C
    T_K = T_temper_C + 273.15
    HJP = T_K * (C_hj + np.log10(max(time_hours, 0.05)))

    # Calibrated softening slope against ASM Vol. 4 tempering curves (e.g. 4140 @ 520 C/2h -> ~36-38 HRC)
    base_tempered_M = 64.0 * np.sqrt(C / 0.40) - 0.0056 * max(0.0, HJP - 9500.0)
    alloy_retardation = (1.6 * Cr + 3.8 * Mo + 1.4 * Si) * (max(0.0, HJP - 11500.0) / 3000.0)

    sec_peak = 0.0
    if 475.0 <= T_temper_C <= 575.0 and (Mo > 0.1 or Cr > 0.8):
        sec_peak = 1.5 * Mo + 0.5 * Cr

    hrc_tempered_M = float(np.clip(base_tempered_M + alloy_retardation + sec_peak, 20.0, 65.0))
    hv_tempered_M = hrc_to_hv(hrc_tempered_M)

    n_nodes = len(as_quenched_HRC)
    tempered_HRC = np.zeros(n_nodes)

    for i in range(n_nodes):
        x_m = phase_results["X_martensite"][i]
        x_other = 1.0 - x_m
        hv_aq = hrc_to_hv(as_quenched_HRC[i])
        hv_m_eff = min(hv_aq, hv_tempered_M)
        hv_other_eff = hv_aq * (1.0 - 0.15 * max(0.0, (T_temper_C - 200.0) / 450.0))
        hv_mixed = x_m * hv_m_eff + x_other * hv_other_eff
        tempered_HRC[i] = hv_to_hrc(hv_mixed)

    return tempered_HRC, float(HJP)

def assess_quench_cracking_flag(time_arr, T_history, phase_results, comp, dia_mm, medium="oil", agitation=1.0):
    """Qualitative quench-cracking flag based on known failure-mode combinations (not a stress FEM)."""
    C = comp.get('C', 0.40)
    base_H = {"oil": 0.35, "polymer": 0.65, "water": 1.20}.get(medium.lower(), 0.35)
    grossmann_H = base_H * (0.7 + 0.3 * agitation)

    delta_T_curve = T_history[:, 0] - T_history[:, -1]
    max_delta_T = float(np.max(delta_T_curve))
    time_of_max_dT = float(time_arr[np.argmax(delta_T_curve)])

    severe_quench = medium.lower() == "water" or (medium.lower() == "polymer" and agitation > 1.3)
    high_carbon_alloy = C >= 0.38 and (comp.get('Cr', 0.0) + comp.get('Ni', 0.0) + comp.get('Mo', 0.0)) >= 0.8

    if severe_quench and high_carbon_alloy and dia_mm >= 40.0:
        is_flagged = True
        message = (
            f"Cracking hazard flag: {medium.lower()} quench + high carbon/alloy ({C:.2f}% C) + "
            f"{dia_mm:.0f} mm section is a known quench-cracking failure mode. (Qualitative rule, not a stress calculation.)"
        )
    elif severe_quench and C >= 0.42:
        is_flagged = True
        message = (
            f"Cracking hazard flag: severe {medium.lower()} quench on {C:.2f}% C steel carries elevated distortion/cracking risk. "
            "(Qualitative rule, not a stress calculation.)"
        )
    else:
        is_flagged = False
        message = "No high-severity quench-cracking combination detected (qualitative screening check only; not a stress model)."

    return {
        "is_flagged": is_flagged,
        "message": message,
        "max_delta_T_C": max_delta_T,
        "time_max_dT_s": time_of_max_dT,
        "grossmann_H": grossmann_H,
    }
def compute_uncertainty_band(
    grade_name, base_comp, chem_mode, radius_m=0.025, medium="oil", T_aust_C=850.0,
    soak_min=30.0, agitation=1.0, T_fluid=30.0, apply_temper=True, T_temper=520.0, t_temper=2.0, n_samples=10
):
    """Monte Carlo uncertainty propagation over chemistry tolerance & +/-25% quench heat-transfer variation."""
    rng = np.random.default_rng(42)
    total_time = recommended_sim_time(radius_m * 2000.0, medium, agitation)
    dt = max(0.08, total_time / 2500.0)

    band_limits = AISI_TOLERANCE_BANDS.get(grade_name)
    samples_aq = []
    samples_final = []
    r_mm_out = None

    for _ in range(n_samples):
        if chem_mode == "Nominal" and band_limits is not None:
            comp_i = {
                el: float(rng.uniform(band_limits["min"][el], band_limits["max"][el]))
                for el in base_comp
            }
        else:
            comp_i = {}
            for el, val in base_comp.items():
                tol = 0.015 if el == "C" else max(0.02, 0.05 * val)
                comp_i[el] = float(np.clip(rng.normal(val, tol * 0.6), 0.0, 4.0))

        agit_i = float(np.clip(agitation * rng.uniform(0.75, 1.25), 0.35, 2.5))

        _, _, _, t_arr, r_arr, T_hist, phases = run_coupled_quench_simulation(
            radius_m=radius_m, T_aust_C=T_aust_C, soak_time_min=soak_min,
            T_fluid=T_fluid, medium=medium, agitation=agit_i,
            comp=comp_i, total_time=total_time, dt=dt, n_nodes=31
        )
        r_mm_out = r_arr * 1000.0
        hrc_aq_i = predict_radial_hardness(t_arr, T_hist, phases, comp_i)
        samples_aq.append(hrc_aq_i)

        if apply_temper:
            hrc_fin_i, _ = calculate_tempered_hardness(hrc_aq_i, phases, comp_i, T_temper_C=T_temper, time_hours=t_temper)
            samples_final.append(hrc_fin_i)
        else:
            samples_final.append(hrc_aq_i)

    arr_aq = np.vstack(samples_aq)
    arr_fin = np.vstack(samples_final)

    return {
        "r_mm": r_mm_out,
        "aq_p10": np.percentile(arr_aq, 10, axis=0),
        "aq_p50": np.percentile(arr_aq, 50, axis=0),
        "aq_p90": np.percentile(arr_aq, 90, axis=0),
        "fin_p10": np.percentile(arr_fin, 10, axis=0),
        "fin_p50": np.percentile(arr_fin, 50, axis=0),
        "fin_p90": np.percentile(arr_fin, 90, axis=0),
        "n_samples": n_samples,
    }

def generate_compliance_report(grade, dia_mm, medium, T_aust, soak_min, T_temp, t_temp,
                               hrc_aq, hrc_temp, flag_data, DI_in, unc_data=None):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    mid_idx = len(hrc_aq) // 2

    lines = [
        "========================================================================",
        "QUENCHIQ SIMULATION SUMMARY (EDUCATIONAL SCREENING ESTIMATE)",
        "NOT a certified record. Not validated for CQI-9 / AMS 2759 compliance.",
        "Verify with measured hardness (ASTM E18) before any production decision.",
        f"Generated Timestamp: {timestamp}",
        "========================================================================",
        "",
        "1. MATERIAL & GEOMETRY SPECIFICATION",
        f"   - Alloy Grade        : {grade}",
        f"   - Section Diameter   : {dia_mm:.1f} mm (Radius: {dia_mm/2.0:.1f} mm)",
        f"   - Ideal Diameter (DI): {DI_in:.2f} inches (ASTM A255)",
        "",
        "2. THERMAL CYCLE PARAMETERS",
        f"   - Austenitizing Temp : {T_aust:.1f} C | Soak Time: {soak_min:.0f} min",
        f"   - Quench Medium      : {medium.upper()} (Grossmann H = {flag_data['grossmann_H']:.2f})",
        f"   - Tempering Cycle    : {T_temp:.1f} C for {t_temp:.1f} hrs",
        "",
        "3. RADIAL HARDNESS PROFILE (NOMINAL & p10-p90 UNCERTAINTY BAND)",
        f"   - Surface Hardness   : {hrc_aq[-1]:.1f} HRC (AQ) --> {hrc_temp[-1]:.1f} HRC (Final)",
        f"   - Mid-Radius Hardness: {hrc_aq[mid_idx]:.1f} HRC (AQ) --> {hrc_temp[mid_idx]:.1f} HRC (Final)",
        f"   - Core Hardness      : {hrc_aq[0]:.1f} HRC (AQ) --> {hrc_temp[0]:.1f} HRC (Final)",
    ]

    if unc_data is not None:
        lines.extend([
            f"   - Surface p10-p90    : {unc_data['fin_p10'][-1]:.1f} to {unc_data['fin_p90'][-1]:.1f} HRC (n={unc_data['n_samples']} MC runs)",
            f"   - Core p10-p90       : {unc_data['fin_p10'][0]:.1f} to {unc_data['fin_p90'][0]:.1f} HRC",
        ])

    lines.extend([
        "",
        "4. THERMAL GRADIENT & QUALITATIVE SCREENING NOTE",
        f"   - Max Thermal Gradient: {flag_data['max_delta_T_C']:.1f} C (at t = {flag_data['time_max_dT_s']:.1f} s)",
        f"   - Screening Note      : {flag_data['message']}",
        "========================================================================"
    ])
    return "\n".join(lines)
