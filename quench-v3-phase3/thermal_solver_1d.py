import numpy as np

def tdma_solver(a, b, c, d):
    """Thomas Algorithm (Tridiagonal Matrix Algorithm) for fast 1D implicit solving."""
    n = len(d)
    c_prime = np.zeros(n - 1)
    d_prime = np.zeros(n)
    x = np.zeros(n)

    c_prime[0] = c[0] / b[0]
    d_prime[0] = d[0] / b[0]

    for i in range(1, n - 1):
        denom = b[i] - a[i - 1] * c_prime[i - 1]
        c_prime[i] = c[i] / denom
        d_prime[i] = (d[i] - a[i - 1] * d_prime[i - 1]) / denom

    d_prime[n - 1] = (d[n - 1] - a[n - 2] * d_prime[n - 2]) / (b[n - 1] - a[n - 2] * c_prime[n - 2])

    x[n - 1] = d_prime[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = d_prime[i] - c_prime[i] * x[i + 1]

    return x

def get_steel_k(T):
    """Temperature-dependent thermal conductivity k(T) [W/(m.K)] for low-alloy steel."""
    T_arr = np.array([20, 200, 400, 600, 750, 800, 900])
    k_arr = np.array([42.6, 42.2, 37.7, 33.1, 28.5, 26.0, 27.2])
    return np.interp(T, T_arr, k_arr)

def get_steel_cp(T):
    """Base specific heat capacity cp(T) [J/(kg.K)] including Curie point peak (~750 C)."""
    T_arr = np.array([20, 200, 400, 600, 700, 750, 800, 900])
    cp_arr = np.array([473, 519, 586, 712, 850, 1150, 620, 640])
    return np.interp(T, T_arr, cp_arr)

H_SCALE = {"water": 1.0, "polymer": 1.0, "oil": 1.0}

def get_quenchant_h(T_surf, medium="oil", agitation=1.0):
    """Dynamic heat transfer coefficient h(T) [W/(m^2.K)] across boiling regimes."""
    if medium.lower() == "water":
        T_points = np.array([20, 100, 250, 450, 650, 750, 850])
        h_points = np.array([1500, 4000, 9500, 12000, 7000, 2500, 1000])
    elif medium.lower() == "polymer":
        T_points = np.array([20, 100, 250, 400, 580, 700, 850])
        h_points = np.array([900, 2200, 5500, 6500, 4500, 1500, 700])
    else:  # Standard quench oil
        T_points = np.array([20, 150, 300, 480, 600, 700, 850])
        h_points = np.array([400, 1000, 2400, 3000, 2600, 1200, 600])

    h_val = np.interp(T_surf, T_points, h_points) * agitation * H_SCALE.get(medium.lower(), 1.0)
    return float(h_val)

def recommended_sim_time(dia_mm, medium="oil", agitation=1.0):
    """Simulation duration (s) sufficient for the core to cool below ~100 C."""
    k = {"water": 0.05, "polymer": 0.09, "oil": 0.13}.get(str(medium).lower(), 0.13)
    return float(min(1800.0, max(60.0, k * dia_mm ** 2 / max(agitation, 0.5) ** 0.3)))

def crank_nicolson_step(T, r, dr, dt, radius_m, T_fluid, medium, agitation, rho, cp_latent_boost):
    """Advance radial temperature profile T by one Crank-Nicolson time step."""
    n_nodes = len(T)
    k_nodes = get_steel_k(T)
    cp_eff = get_steel_cp(T) + cp_latent_boost
    alpha_nodes = k_nodes / (rho * cp_eff)
    h_surf = get_quenchant_h(T[-1], medium=medium, agitation=agitation)

    a = np.zeros(n_nodes - 1)
    b = np.zeros(n_nodes)
    c = np.zeros(n_nodes - 1)
    d = np.zeros(n_nodes)

    # 1. Center node (i = 0)
    Fo_0 = (alpha_nodes[0] * dt) / (dr ** 2)
    b[0] = 1.0 + 2.0 * Fo_0
    c[0] = -2.0 * Fo_0
    d[0] = (1.0 - 2.0 * Fo_0) * T[0] + 2.0 * Fo_0 * T[1]

    # 2. Interior nodes (i = 1 to n_nodes - 2)
    for i in range(1, n_nodes - 1):
        r_i = r[i]
        k_minus = 0.5 * (k_nodes[i - 1] + k_nodes[i])
        k_plus = 0.5 * (k_nodes[i] + k_nodes[i + 1])

        cap = rho * cp_eff[i] * (dr ** 2) / dt
        coeff_minus = 0.5 * (k_minus / cap) * (1.0 - dr / (2.0 * r_i))
        coeff_plus = 0.5 * (k_plus / cap) * (1.0 + dr / (2.0 * r_i))

        a[i - 1] = -coeff_minus
        b[i] = 1.0 + coeff_minus + coeff_plus
        c[i] = -coeff_plus

        d[i] = (
            coeff_minus * T[i - 1]
            + (1.0 - coeff_minus - coeff_plus) * T[i]
            + coeff_plus * T[i + 1]
        )

    # 3. Surface node (i = n_nodes - 1)
    k_surf = k_nodes[-1]
    Fo_surf = (alpha_nodes[-1] * dt) / (dr ** 2)
    Biot_grid = (h_surf * dr) / k_surf
    factor_surf = 1.0 + dr / (2.0 * radius_m)

    a[n_nodes - 2] = -Fo_surf
    b[n_nodes - 1] = 1.0 + Fo_surf * (1.0 + Biot_grid * factor_surf)

    d[n_nodes - 1] = (
        Fo_surf * T[n_nodes - 2]
        + (1.0 - Fo_surf * (1.0 + Biot_grid * factor_surf)) * T[n_nodes - 1]
        + 2.0 * Fo_surf * Biot_grid * factor_surf * T_fluid
    )

    return tdma_solver(a, b, c, d)

def solve_1d_thermal_engine(
    radius_m=0.025,
    T_initial=850.0,
    T_fluid=30.0,
    medium="oil",
    agitation=1.0,
    rho=7850.0,
    Ms=350.0,
    Mf=150.0,
    total_time=40.0,
    dt=0.05,
    n_nodes=51
):
    """Uncoupled thermal solver entry point (retained for analytic verification tests)."""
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
    time_array = np.linspace(0.0, total_time, n_steps + 1)

    T_history = np.zeros((n_steps + 1, n_nodes))
    T = np.full(n_nodes, T_initial, dtype=float)
    T_history[0, :] = T

    for step in range(1, n_steps + 1):
        T = crank_nicolson_step(T, r, dr, actual_dt, radius_m, T_fluid, medium, agitation, rho, np.zeros(n_nodes))
        T_history[step, :] = T

    return time_array, r, T_history
