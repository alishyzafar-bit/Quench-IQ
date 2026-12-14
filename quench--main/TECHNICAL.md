# QuenchIQ technical notes

## Models
- Thermal: 1D radial Crank-Nicolson. Latent heat is returned to the temperature field in the step that releases it.
- Kinetics: JMAK/Scheil (ferrite-pearlite, bainite), Koistinen-Marburger (martensite). Hardness: Maynier.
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

## Published carbon baseline
On the 15 tempering points: MAE 4.51, RMSE 5.06, max 8.75 HRC (fitted baseline: 0.99 / 1.13 / 2.16).
Set BASELINE = "published" in `tempering_model.py` to use it. Its temperature column does not agree with
the Hollomon-Jaffe formula supplied, which should be checked against the original figure.

## Limits
- Data in `validation_data/` was transcribed from user-supplied text; source attributions are unverified.
- Tempering agreement is calibration, not independent validation. A baseline fitted on 1045 alone missed 4140/4340 by up to 4.3 HRC (with a simpler 4-term baseline).
- Bar cores: 1045 25 mm water predicts 58.3 vs 47; 4140 150 mm oil predicts 31.3 vs 38.5 with benchmark chemistry
  (38.7 with app nominal chemistry at 850 C). The solver is very sensitive to small Cr/Ni changes.
- Targets below 20 HRC (1045 J24, J32) are outside the model's floor.
- The Report tab's Jominy overlay reads `validation_data/`.
- Geometry is a long cylinder only. Not validated for CQI-9 or AMS 2759.

## Test
`pytest -q`. One test is a strict expected failure recording the bar-core gap.
