"""Fit radial-solver multipliers to split=train bar points only, then report the hold-out."""
import sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
import metallurgy_solver_1d as m
from thermal_solver_1d import recommended_sim_time

DATA = pd.read_csv("validation_data/radial_bar_expanded_24pts.csv")
KEYS = list(m.CAL)


def predict(row, cal, steps=1500):
    m.CAL.update(cal)
    comp = {e: row[e + "_wt"] for e in ("C", "Mn", "Si", "Ni", "Cr", "Mo")}
    tt = recommended_sim_time(row["bar_diameter_mm"], row["quenchant"])
    *_, t, _, T, ph = m.run_coupled_quench_simulation(
        row["bar_diameter_mm"] / 2000.0, 845.0, 30.0, 30.0, row["quenchant"], 1.0, comp, tt,
        dt=max(0.05, tt / steps), n_nodes=31)
    return float(m.predict_radial_hardness(t, T, ph, comp)[0 if row["radial_pos"] == "center_r0" else 15])


def stats(split, cal, pool):
    rows = DATA[DATA.split == split].to_dict("records")
    p = np.array(pool.starmap(predict, [(r, cal) for r in rows]))
    e = p - [r["target_hrc"] for r in rows]
    inside = sum(r["min_hrc"] <= v <= r["max_hrc"] for r, v in zip(rows, p))
    return f"{split}: MAE {np.abs(e).mean():.2f} RMSE {np.sqrt((e**2).mean()):.2f} max {np.abs(e).max():.1f} inside {inside}/{len(rows)}"


if __name__ == "__main__":
    train = DATA[DATA.split == "train"].to_dict("records")
    with Pool() as pool:
        def res(x):
            cal = dict(zip(KEYS, np.exp(x)))
            return np.array(pool.starmap(predict, [(r, cal, 600) for r in train])) - [r["target_hrc"] for r in train]
        base = dict.fromkeys(KEYS, 1.0)
        print("before", stats("train", base, pool), "|", stats("test", base, pool))
        fits = []
        for start in ([0, 0, 0, 0, 0], [1.5, 0, 0, -0.5, 0], [-1, 1, 0.3, -1, -0.3]):
            fits.append(least_squares(res, start, bounds=([-3, -3, -1.6, -1.6, -1], [4, 4, 0.7, 0.7, 0.7]),
                                      diff_step=0.08, loss="soft_l1", f_scale=3.0, max_nfev=14))
        best = min(fits, key=lambda f: f.cost)
        cal = {k: round(float(v), 4) for k, v in zip(KEYS, np.exp(best.x))}
        print("CAL", cal)
        print(stats("train", cal, pool))
        print(stats("test", cal, pool))
