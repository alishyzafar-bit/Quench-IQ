# QuenchIQ technical notes

## Models
- Thermal: 1D radial Crank-Nicolson. Latent heat is returned to the temperature field in the step that releases it.
- Kinetics: JMAK/Scheil (ferrite-pearlite, bainite), Koistinen-Marburger (martensite). For non-isothermal diffusional growth, the solver accumulates normalized time `dt/t50(T)` after Scheil incubation; the resulting JMAK fraction is `1 - exp(-ln(2) * q**n)`. This is an additive reduced-time approximation using the local isothermal half-time, not a fully mechanistic non-isothermal transformation model. Its kinetic parameters remain empirical and require independent CCT/TTT validation. Hardness: Maynier.
- Jominy: separate DI-based curve correlation. It is not the radial solver.
- Tempering: HV = baseline(C, P) + sum(wt% x delta-HV(P)), P = T[R](21.3 - 5.8C + log10 t)/1000. Mo_with_Cr applies when Cr >= 0.5.
  Baseline is a 6-coefficient least-squares fit (`tempering_model.py`). P is clamped at 16, increments hold below P = 20,
  and softening ramps in from 100 to 205 C. Non-martensite softens at 0.3 of the martensite amount (assumption).

## Validation
| Check | Points | MAE (HRC) | RMSE (HRC) | Worst | Inside min-max |
|---|---|---|---|---|---|
| All Jominy + bar cores | 33 | 2.85 | 4.19 | 11.3 | 25 |
| Jominy correlation | 26 | 1.96 | 3.10 | 9.4 | 23 |
| Radial solver, bar cores | 7 | 6.18 | 6.85 | 11.3 | 2 |
| Tempering (calibration) | 15 | 0.99 | 1.13 | 2.16 | - |

## Radial solver, 24-point bar set (12 train / 12 test)
| Kinetics | Split | MAE | RMSE | Worst | Inside range |
|---|---|---|---|---|---|
| Default (shipped) | train | 8.23 | 11.02 | 28.2 | 5/12 |
| Default (shipped) | test | 6.69 | 8.51 | 21.1 | 5/12 |
| Calibrated on train (not shipped) | train | 3.19 | 4.02 | 8.4 | 10/12 |
| Calibrated on train (not shipped) | test | 4.07 | 4.65 | 6.9 | 6/12 |

Target (test MAE <= 2.5, 12/12 inside) was not met. The search hit its lower bounds on heat transfer
(water h x0.20, oil x0.32), which is not physical, so it points to a model structure problem. Search values:
HARDENABILITY_EXPONENT 0.99, FP_TIME_SCALE 3.49, BAINITE_TIME_SCALE 0.89. Calibration used 500 time steps,
21 nodes and a 1.5x longer window; test points interleave with train sizes, so this is an interpolation test.

NOTE (phase 3): the figures in the table above come from the earlier `calibrate_radial.py` protocol and
were not reproduced with the shipped `fit_solver.py`. The reproduced numbers are in the phase 3 notes below;
use those when quoting this build.

## Published carbon baseline
On the 15 tempering points: MAE 4.51, RMSE 5.06, max 8.75 HRC (fitted baseline: 0.99 / 1.13 / 2.16).
Set BASELINE = "published" in `tempering_model.py` to use it. Its temperature column does not agree with
the Hollomon-Jaffe formula supplied, which should be checked against the original figure.

## Limits
- Data in `validation_data/` was transcribed from user-supplied text; source attributions are unverified.
- Tempering agreement is calibration, not independent validation. A baseline fitted on 1045 alone missed 4140/4340 by up to 4.3 HRC (with a simpler 4-term baseline).
- Bar cores: 1045 25 mm water predicts 58.2 vs 47; 4140 150 mm oil predicts 31.2 vs 38.5 with benchmark chemistry
  (38.6 with app nominal chemistry at 850 C). The solver is very sensitive to small Cr/Ni changes.
- Targets below 20 HRC (1045 J24, J32) are outside the model's floor.
- The Report tab's Jominy overlay reads `validation_data/`.
- Geometry is a long cylinder only. Not validated for CQI-9 or AMS 2759.

## Phase 2 change notes
- Diffusional transformation growth no longer reconstructs an equivalent isothermal time from the current temperature-dependent JMAK coefficient at every step. It now tracks cumulative normalized growth time after incubation.
- If incubation completes partway through a numerical step, only the remaining portion of that step contributes to growth.
- Both uncoupled and coupled solvers use a uniform actual time step that reaches the requested final time exactly, with `actual_dt <= requested dt`.
- Regression coverage includes constant-temperature JMAK behaviour, temperature-dependent reduced-time accumulation, incubation crossing within a step, and coupled-solver time-grid consistency.
- This change is a numerical-consistency improvement, not proof of predictive accuracy. Do not claim the kinetics are physically validated until checked against traceable independent CCT/TTT measurements.

## Test
Run model and validation suites separately with `pytest -q tests/test_model.py` and `pytest -q tests/test_validation.py`. One strict expected failure records the known bar-core range gap. The Streamlit UI test requires the application dependencies from `requirements.txt`.


## Phase 3 change notes

### Reproduced calibration with the shipped fitter
`python fit_solver.py` (5 multipliers, 600 time steps, 31 nodes, default sim window, 3 starts):

| Kinetics | Split | MAE | RMSE | Worst | Inside |
|---|---|---|---|---|---|
| Default | train | 8.14 | 10.96 | 28.2 | 5/12 |
| Default | test | 6.63 | 8.49 | 21.0 | 6/12 |
| Calibrated on train (not shipped) | train | 3.33 | 4.06 | 8.0 | 8/12 |
| Calibrated on train (not shipped) | test | 5.06 | 6.18 | 13.7 | 6/12 |

Fitted multipliers: water 0.51, oil 0.91, hardenability exponent 1.41, ferrite-pearlite time scale 0.31,
bainite time scale 17.4. Applied to the 7-point bar-core benchmark the same multipliers give MAE 6.02 and
worst 13.7 (default: 6.15 and 11.2), i.e. the benchmark does not improve. Not written into the defaults.

### Four structural reruns (default parameters otherwise unchanged)
| Change | Bar-core MAE | Worst | Inside | Hold-out MAE |
|---|---|---|---|---|
| none (shipped) | 6.14 | 11.2 | 2/7 | 6.63 |
| hardenability exponent 0 | 18.29 | 26.7 | 0/7 | 13.98 |
| hardenability exponent 2.5 | 8.44 | 17.4 | 1/7 | 8.58 |
| bainite without DI scaling | 11.26 | 14.9 | 0/7 | 8.92 |
| exponent 2.5 + bainite without DI scaling | 8.79 | 14.3 | 1/7 | 7.61 |

With exponent 0 the 4140 100 mm and 150 mm cores fall to the 20 HRC conversion bound. With bainite no longer
retarded by the DI term the bainite fraction rises to 0.82-1.00 at 4140/4340 but the hardness drops well below
the references (4140 50 mm: 43.7 vs 51). No variant improves either score, so the shipped configuration stands.

Bainite activity in the shipped configuration never exceeds 0.15; at 4140 150 mm oil the core is 0.72
ferrite-pearlite, 0.18 martensite, 0.09 bainite.

### Out-of-sample checks for the correlation modules
| Module | In-sample MAE | Leave-one-out MAE | LOO RMSE | LOO worst |
|---|---|---|---|---|
| Jominy (26 points) | 1.96 | 2.24 | 3.48 | 9.40 |
| Tempering fitted baseline (15 points) | 0.99 | 1.69 | 1.93 | 3.50 |

Trivial baselines for comparison: constant fully-martensitic hardness on the Jominy points gives MAE 14.31;
the published tempering baseline gives MAE 4.51, RMSE 5.06, worst 8.75.

### Data audit
`python data_audit.py` reports 6 conflicting nominal bar conditions out of 24 (see the report's Section 6.2).
The largest is AISI 1045 25 mm water centre: 47 HRC (42-52) in `jominy_and_bar_benchmarks.csv` vs 30 HRC
(26-35) in `radial_bar_expanded_24pts.csv`.

### Fixed in this build
- `industrial_features.calculate_tempered_hardness` reported a Kelvin-based Hollomon-Jaffe parameter with a
  different carbon term from the one `tempering_model` uses. It now returns the model's own normalised
  parameter, so the printed value and the parameter grid agree.
- `hardness_utils` gained `below_hrc_range()` and `hv_to_hrc_with_flag()`, so an output pinned at the 20 HRC
  end of the ASTM E140 table can be identified instead of being read as a prediction.
- New modules: `data_audit.py`; new helpers: `tempering_model.leave_one_out_errors()`,
  `jominy_calibration.leave_one_out_summary()`.
- Tests: 44 passed, 1 strict xfail (45 collected) over `tests/test_model.py` and `tests/test_validation.py`.
  Six new tests cover the two leave-one-out checks, the data audit, the Hollomon-Jaffe consistency, the
  full-martensite tempering path and the conversion-floor flag. `tests/test_app.py` still needs the app
  dependencies from `requirements.txt` and was not run.
