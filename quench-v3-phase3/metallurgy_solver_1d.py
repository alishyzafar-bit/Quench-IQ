import numpy as np
from hardness_utils import hv_to_hrc, max_martensite_hrc, grossmann_di_inch
from thermal_solver_1d import crank_nicolson_step, get_steel_cp

# Transformation latent heats [J/kg]
# Hardenability calibration: transformation kinetics are scaled by the alloy's own
# Grossmann ideal diameter, so the CCT behaviour agrees with the DI the app reports.
DI_REFERENCE_INCH = 0.90      # a plain 1045-type steel: unmodified kinetics
HARDENABILITY_EXPONENT = 1.0  # incubation time scales with the DI ratio (1.0 = linear)

# Calibrated on the split=train rows of validation_data/radial_bar_expanded_24pts.csv (fit_solver.py)
CAL = {"fp": 1.0, "bain": 1.0, "exp": 1.0, "h_water": 1.0, "h_oil": 1.0}

FP_TIME_SCALE = 1.0
BAINITE_TIME_SCALE = 1.0

LATENT_HEAT = {
    "fp": 75000.0,
    "bainite": 78000.0,
    "martensite": 80000.0,
}

def calculate_pags(T_aust_C, soak_time_min, d0_um=15.0):
    T_K = T_aust_C + 273.15
    t_sec = soak_time_min * 60.0
    R = 8.314

    m = 2.5
    A = 1.5e14
    Q_act = 285000.0

    d_gamma = (d0_um**m + A * t_sec * np.exp(-Q_act / (R * T_K))) ** (1.0 / m)
    d_mm = d_gamma / 1000.0
    astm_G = -2.0 * np.log2(d_mm / 0.3535)
    return float(d_gamma), float(astm_G)

def calculate_critical_temps(comp, d_gamma_um=20.0):
    C = comp.get('C', 0.40)
    Mn = comp.get('Mn', 0.80)
    Si = comp.get('Si', 0.25)
    Cr = comp.get('Cr', 0.0)
    Ni = comp.get('Ni', 0.0)
    Mo = comp.get('Mo', 0.0)

    Ae3 = 910.0 - 203.0 * np.sqrt(C) - 15.2 * Ni + 44.7 * Si + 31.5 * Mo - 30.0 * Mn
    Ae1 = 723.0 - 10.7 * Mn - 16.9 * Ni + 29.1 * Si + 16.9 * Cr
    Bs = 830.0 - 270.0 * C - 90.0 * Mn - 37.0 * Ni - 70.0 * Cr - 83.0 * Mo

    grain_effect = 12.0 * (1.0 - np.exp(-0.04 * (d_gamma_um - 15.0)))
    Ms = (
        545.0
        - 423.0 * C
        - 30.4 * Mn
        - 7.5 * Si
        - 12.1 * Cr
        - 17.7 * Ni
        - 7.5 * Mo
        + grain_effect
    )
    return {"Ae3": float(Ae3), "Ae1": float(Ae1), "Bs": float(Bs), "Ms": float(Ms)}

def jmak_incubation_and_rate(T, phase, comp, d_gamma_um, temps, kine_scale=1.0):
    C = comp.get('C', 0.40)
    Mn = comp.get('Mn', 0.80)
    Cr = comp.get('Cr', 0.0)
    Ni = comp.get('Ni', 0.0)
    Mo = comp.get('Mo', 0.0)

    alloy_factor = np.exp(1.8 * C + 0.9 * Mn + 1.1 * Cr + 0.4 * Ni + 1.6 * Mo)
    grain_factor = (d_gamma_um / 20.0) ** 0.35
    retardation = alloy_factor * grain_factor * kine_scale

    if phase == "ferrite_pearlite":
        Ae3 = temps["Ae3"]
        Bs = temps["Bs"]
        if T >= Ae3 or T <= Bs:
            return np.inf, 0.0, 1.5

        T_nose = 620.0
        tau_inc = 0.08 * FP_TIME_SCALE * CAL["fp"] * retardation * np.exp(((T - T_nose) ** 2) / (2.0 * (55.0 ** 2)))
        n = 1.5
        t_50 = 3.5 * tau_inc
        b = np.log(2.0) / (t_50 ** n)
        return tau_inc, b, n

    elif phase == "bainite":
        Bs = temps["Bs"]
        Ms = temps["Ms"]
        if T >= Bs or T <= Ms:
            return np.inf, 0.0, 2.0

        T_nose = 0.5 * (Bs + Ms) + 20.0
        tau_inc = 0.12 * BAINITE_TIME_SCALE * CAL["bain"] * retardation * np.exp(((T - T_nose) ** 2) / (2.0 * (45.0 ** 2)))
        n = 2.0
        t_50 = 3.0 * tau_inc
        b = np.log(2.0) / (t_50 ** n)
        return tau_inc, b, n

    return np.inf, 0.0, 1.0

def _advance_jmak_phase(
    state, node, incubation_key, growth_key, phase_fraction,
    available_fraction, dt, tau_inc, b, n,
):
    """Advance one diffusional transformation using additive normalized JMAK time.

    Incubation follows Scheil additivity. After incubation, the growth clock
    accumulates dt/t50(T), where t50 is the local isothermal half-time. This
    is an explicit non-isothermal additivity approximation; it avoids
    reconstructing an equivalent isothermal time using only the *current*
    temperature-dependent JMAK coefficient.
    """
    if (
        not np.isfinite(tau_inc) or tau_inc <= 0.0
        or not np.isfinite(b) or b <= 0.0
        or not np.isfinite(n) or n <= 0.0
        or dt <= 0.0
    ):
        return phase_fraction, 0.0

    incubation_before = state[incubation_key][node]
    incubation_increment = dt / tau_inc
    if incubation_before < 1.0:
        # If incubation finishes during this step, only the remaining part
        # of the step contributes to diffusional growth.
        if incubation_increment <= 0.0:
            active_dt = 0.0
        else:
            fraction_after_incubation = np.clip(
                (incubation_before + incubation_increment - 1.0)
                / incubation_increment,
                0.0,
                1.0,
            )
            active_dt = dt * fraction_after_incubation
        state[incubation_key][node] = incubation_before + incubation_increment
    else:
        active_dt = dt

    if active_dt <= 0.0:
        return phase_fraction, 0.0

    t50 = (np.log(2.0) / b) ** (1.0 / n)
    if not np.isfinite(t50) or t50 <= 0.0:
        return phase_fraction, 0.0

    state[growth_key][node] += active_dt / t50
    normalized_fraction = 1.0 - np.exp(
        -np.log(2.0) * state[growth_key][node] ** n
    )
    normalized_fraction = float(np.clip(normalized_fraction, 0.0, 1.0))

    # The JMAK fraction is applied to the phase-specific pool (existing
    # product plus currently available austenite), preserving competition
    # with the other transformation products.
    phase_pool = max(phase_fraction + available_fraction, 0.0)
    target_fraction = normalized_fraction * phase_pool
    increment = min(max(target_fraction - phase_fraction, 0.0), available_fraction)
    return phase_fraction + increment, increment


def _step_phase_kinetics(T_prev, T_curr, dt, state, comp, d_gamma, temps, kine_scale=1.0):
    """Advance phase fractions for all nodes over one time step dt and return increments."""
    n_nodes = len(T_curr)
    Ms = temps["Ms"]
    alpha_m = 0.011

    dx_fp_arr = np.zeros(n_nodes)
    dx_b_arr = np.zeros(n_nodes)
    dx_m_arr = np.zeros(n_nodes)

    for node in range(n_nodes):
        T_avg = 0.5 * (T_curr[node] + T_prev[node])
        if T_curr[node] < state["T_min"][node]:
            state["T_min"][node] = T_curr[node]

        x_fp = state["x_fp"][node]
        x_b = state["x_b"][node]
        x_m = state["x_m"][node]

        x_aust_rem = max(0.0, 1.0 - (x_fp + x_b + x_m))
        if x_aust_rem <= 1e-5:
            continue

        # 1. Ferrite / Pearlite: Scheil incubation + additive normalized JMAK growth.
        if temps["Bs"] < T_avg < temps["Ae3"]:
            tau_inc, b, n = jmak_incubation_and_rate(
                T_avg, "ferrite_pearlite", comp, d_gamma, temps, kine_scale
            )
            x_fp, dx_fp_arr[node] = _advance_jmak_phase(
                state, node, "scheil_fp", "growth_fp", x_fp,
                x_aust_rem, dt, tau_inc, b, n,
            )

        # 2. Bainite: recompute the remaining pool after ferrite/pearlite growth.
        x_aust_rem = max(0.0, 1.0 - (x_fp + x_b + x_m))
        if Ms < T_avg <= temps["Bs"] and x_aust_rem > 1e-5:
            tau_inc, b, n = jmak_incubation_and_rate(
                T_avg, "bainite", comp, d_gamma, temps, kine_scale
            )
            x_b, dx_b_arr[node] = _advance_jmak_phase(
                state, node, "scheil_b", "growth_b", x_b,
                x_aust_rem, dt, tau_inc, b, n,
            )

        # 3. Martensite (Koistinen-Marburger), based on the minimum temperature reached.
        x_aust_before_m = max(0.0, 1.0 - (x_fp + x_b))
        if T_curr[node] < Ms and x_aust_before_m > 1e-5:
            km_fraction = 1.0 - np.exp(-alpha_m * (Ms - state["T_min"][node]))
            new_xm = x_aust_before_m * km_fraction
            if new_xm > x_m:
                dx_m_arr[node] = new_xm - x_m
                x_m = new_xm

        state["x_fp"][node] = x_fp
        state["x_b"][node] = x_b
        state["x_m"][node] = x_m

    return dx_fp_arr, dx_b_arr, dx_m_arr

def run_coupled_quench_simulation(
    radius_m, T_aust_C, soak_time_min, T_fluid, medium, agitation,
    comp, total_time, dt=0.05, n_nodes=31, rho=7850.0
):
    """Coupled 1D thermal + metallurgical loop where actual phase increments feed back latent heat."""
    agitation = agitation * CAL.get("h_" + medium.lower(), 1.0)
    d_gamma, astm_G = calculate_pags(T_aust_C, soak_time_min)
    temps = calculate_critical_temps(comp, d_gamma)
    DI_inch = grossmann_di_inch(comp, astm_G)
    kine_scale = (max(DI_inch, 0.2) / DI_REFERENCE_INCH) ** (HARDENABILITY_EXPONENT * CAL["exp"])

    if not np.isfinite(radius_m) or radius_m <= 0:
        raise ValueError("radius_m must be a finite positive value")
    if not np.isfinite(total_time) or total_time <= 0:
        raise ValueError("total_time must be a finite positive value")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be a finite positive value")
    if not isinstance(n_nodes, (int, np.integer)) or n_nodes < 3:
        raise ValueError("n_nodes must be an integer of at least 3")

    dr = radius_m / (n_nodes - 1)
    r = np.linspace(0, radius_m, n_nodes)
    n_steps = int(np.ceil(total_time / dt))
    actual_dt = total_time / n_steps
    time_arr = np.linspace(0.0, total_time, n_steps + 1)

    T_history = np.zeros((n_steps + 1, n_nodes))
    T = np.full(n_nodes, T_aust_C, dtype=float)
    T_history[0, :] = T
    no_boost = np.zeros(n_nodes)

    state = {
        "scheil_fp": np.zeros(n_nodes),
        "scheil_b": np.zeros(n_nodes),
        "growth_fp": np.zeros(n_nodes),
        "growth_b": np.zeros(n_nodes),
        "x_fp": np.zeros(n_nodes),
        "x_b": np.zeros(n_nodes),
        "x_m": np.zeros(n_nodes),
        "T_min": np.full(n_nodes, T_aust_C, dtype=float),
    }

    for step in range(1, n_steps + 1):
        T_new = crank_nicolson_step(
            T, r, dr, actual_dt, radius_m, T_fluid, medium, agitation, rho, no_boost
        )
        dx_fp, dx_b, dx_m = _step_phase_kinetics(
            T, T_new, actual_dt, state, comp, d_gamma, temps, kine_scale
        )

        # Return this step's latent heat in the same step (no lag, energy conserving)
        dH = sum(d * LATENT_HEAT[k] for d, k in ((dx_fp, "fp"), (dx_b, "bainite"), (dx_m, "martensite")))
        T_new = T_new + dH / get_steel_cp(T_new)

        T = T_new
        T_history[step, :] = T

    X_retained = np.maximum(0.0, 1.0 - (state["x_fp"] + state["x_b"] + state["x_m"]))
    phase_results = {
        "PAGS_um": d_gamma,
        "ASTM_G": astm_G,
        "critical_temps": temps,
        "DI_inch": DI_inch,
        "kine_scale": kine_scale,
        "X_fp": state["x_fp"],
        "X_bainite": state["x_b"],
        "X_martensite": state["x_m"],
        "X_retained": X_retained,
    }
    return d_gamma, astm_G, temps, time_arr, r, T_history, phase_results

def predict_radial_hardness(time_arr, T_history, phase_results, comp):
    C = comp.get('C', 0.40)
    Mn = comp.get('Mn', 0.80)
    Si = comp.get('Si', 0.25)
    Cr = comp.get('Cr', 0.0)
    Ni = comp.get('Ni', 0.0)
    Mo = comp.get('Mo', 0.0)

    n_nodes = T_history.shape[1]
    HRC_profile = np.zeros(n_nodes)

    for node in range(n_nodes):
        T_col = T_history[:, node]
        idx_700 = np.argmin(np.abs(T_col - 700.0))
        if 0 < idx_700 < len(time_arr) - 1:
            dT = T_col[idx_700 - 1] - T_col[idx_700 + 1]
            dt = time_arr[idx_700 + 1] - time_arr[idx_700 - 1]
            Vr = max((dT / dt) * 3600.0, 1.0)
        else:
            Vr = 3600.0

        log_Vr = np.log10(Vr)

        HV_m = 127 + 949*C + 27*Si + 11*Mn + 8*Ni + 16*Cr + 21*log_Vr
        HV_b = -323 + 185*C + 330*Si + 153*Mn + 65*Ni + 144*Cr + 191*Mo + log_Vr*(89 + 53*C - 55*Si - 22*Mn - 10*Ni - 20*Cr - 33*Mo)
        HV_fp = 42 + 223*C + 53*Si + 30*Mn + 12.6*Ni + 7*Cr + 19*Mo + log_Vr*(10 - 19*Si + 4*Ni + 8*Cr)
        HV_ra = 300.0

        HV_total = (
            phase_results["X_martensite"][node] * HV_m
            + phase_results["X_bainite"][node] * HV_b
            + phase_results["X_fp"][node] * HV_fp
            + phase_results["X_retained"][node] * HV_ra
        )

        HRC = hv_to_hrc(HV_total)
        HRC = min(HRC, max_martensite_hrc(C))
        HRC_profile[node] = HRC

    return HRC_profile
