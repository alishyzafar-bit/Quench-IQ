"""Fit solver calibration on split=train only. Run from the repo root: python -m scripts.calibrate"""
import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize

import metallurgy_solver_1d as ms
from thermal_solver_1d import recommended_sim_time

KEYS = ["h_water", "h_oil", "fp", "bainite", "exponent"]


def predict(r, steps=1500):
    c = {e: getattr(r, e + "_wt") for e in ("C", "Mn", "Si", "Ni", "Cr", "Mo")}
    # slower calibrated h needs a longer window than the app default
    tt = 1.5 * recommended_sim_time(r.bar_diameter_mm, r.quenchant)
    *_, t, _, T, ph = ms.run_coupled_quench_simulation(
        r.bar_diameter_mm / 2000.0, 845.0, 30.0, 30.0, r.quenchant, 1.0, c, tt, dt=tt / steps, n_nodes=31)
    return float(ms.predict_radial_hardness(t, T, ph, c)[0 if r.radial_pos == "center_r0" else 15])


if __name__ == "__main__":
    train = list(pd.read_csv("validation_data/radial_bar_expanded_24pts.csv").query("split=='train'").itertuples())
    start, best = time.time(), [1e9, None]

    def loss(x):
        if time.time() - start > 270:
            raise TimeoutError
        ms.CAL.update(zip(KEYS, [*np.exp(x[:4]), x[4]]))
        e = np.array([predict(r, 600) - r.target_hrc for r in train])
        v = float(np.mean(np.sqrt(1 + e ** 2)))
        if v < best[0]:
            best[:] = [v, dict(ms.CAL)]
        return v

    rng = np.random.default_rng(0)
    try:
        x0s = [np.array([0, 0, 0, 0, 1.0])] + [np.r_[rng.uniform(-2, 1, 4), rng.uniform(0, 1.5)] for _ in range(60)]
        x0 = min(x0s, key=loss)
        while True:
            x0 = minimize(loss, x0, method="Nelder-Mead", options={"maxiter": 250}).x
    except TimeoutError:
        print(best)
