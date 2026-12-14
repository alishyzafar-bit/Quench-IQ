"""Inverse design: which grade, quenchant and tempering temperature give a target core hardness?"""
import numpy as np

from industrial_features import AISI_TOLERANCE_BANDS, calculate_tempered_hardness
from metallurgy_solver_1d import run_coupled_quench_simulation, predict_radial_hardness
from thermal_solver_1d import recommended_sim_time


def design_search(target, dia_mm, T_aust, soak_min, agitation, T_fluid):
    rows = []
    temps = np.arange(150.0, 681.0, 5.0)
    for grade, band in AISI_TOLERANCE_BANDS.items():
        comp = band["nom"]
        for medium in ("oil", "polymer", "water"):
            total = recommended_sim_time(dia_mm, medium, agitation)
            _, _, crit, t, _, T, ph = run_coupled_quench_simulation(
                dia_mm / 2000.0, T_aust, soak_min, T_fluid, medium, agitation,
                comp, total, dt=max(0.05, total / 1500.0))
            if T_aust < crit["Ae3"] + 20.0:
                continue
            aq = predict_radial_hardness(t, T, ph, comp)
            cores = [calculate_tempered_hardness(aq, ph, comp, x, 2.0)[0][0] for x in temps]
            i = int(np.argmin(np.abs(np.array(cores) - target)))
            if abs(cores[i] - target) <= 1.0:
                rows.append({"Grade": grade, "Quenchant": medium, "Temper (°C)": int(temps[i]),
                             "Core HRC": round(float(cores[i]), 1),
                             "Surface HRC": round(float(calculate_tempered_hardness(aq, ph, comp, temps[i], 2.0)[0][-1]), 1)})
    return rows
