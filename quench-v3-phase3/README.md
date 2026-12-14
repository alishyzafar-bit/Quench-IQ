# QuenchIQ

Educational Streamlit simulator for quenching and tempering of plain-carbon and low-alloy steels (1045, 4140, 4340).
It is a screening tool, not a certified design or compliance tool.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Test

```bash
pip install -r requirements-dev.txt
pytest -q
```

## Layout

```text
app.py                    Streamlit UI
thermal_solver_1d.py      1D radial Crank-Nicolson solver, k(T), cp(T), h(T), latent heat
metallurgy_solver_1d.py   Prior-austenite grain size, Ae1/Ae3/Bs/Ms, DI-coupled JMAK/Scheil + Koistinen-Marburger, Maynier hardness
jominy_calibration.py     ASTM A255 DI, Jominy curve, live benchmark error
industrial_features.py    Tempering, crack-risk heuristic, AISI chemistry band, run summary
phase_diagram.py         Fe-Fe3C phase diagram tab with this alloy's Ae3/Ae1/Ms overlaid
hardness_utils.py         ASTM E140 HV->HRC conversion, martensite hardness ceiling
tests/                    pytest suite (analytic solver check, physical limits, app smoke test)
.streamlit/config.toml    Theme
```

## Validation

Benchmarks are attributed to SAE J1268 / ASTM A255, Lamont / ASM Vol. 4 and Grange-Baughman (attributions unverified). Details in `TECHNICAL.md`.

| Check | Points | MAE (HRC) | RMSE (HRC) | Worst | Inside min-max |
|---|---|---|---|---|---|
| All Jominy + bar cores | 33 | 2.85 | 4.19 | 11.3 | 25 |
| Jominy correlation | 26 | 1.96 | 3.10 | 9.4 | 23 |
| Radial solver, bar cores | 7 | 6.18 | 6.85 | 11.3 | 2 |
| Tempering (calibration) | 15 | 0.99 | 1.13 | 2.16 | - |

Blind 12-point bar hold-out: MAE 6.7 HRC, 5 of 12 inside range.

## Model behaviour worth knowing

- Transformation kinetics for ferrite/pearlite and bainite are scaled by the alloy's own Grossmann ideal
  diameter (`HARDENABILITY_EXPONENT` in `metallurgy_solver_1d.py`). This keeps the CCT behaviour consistent
  with the DI the app reports: 4140 at 50 mm in oil hardens through (DI ~5.5 in), while 150 mm does not.
- The headline run uses 1500 time steps; a test checks large 4140 sections against 20000 steps (within 1.5 HRC).
- Critical temperatures use Andrews-type correlations without the Cr and Cu terms. For 4140 the model's
  Ae3 (771 degC) is about 20 degC below the handbook Ac3 (~790 degC). The value is used consistently
  throughout, including the austenitization guard.

## Known limitations

- Tempering baseline is fitted to the supplied curves, so it is not independently validated.
- The radial solver misses 5 of 7 benchmark bar-core ranges.

- The Jominy curve shape is fitted to only 3 grades, and the fit is uneven: worst single-point error is 10.4 HRC. Do not extrapolate to other grades without adding benchmark data.
- The phase diagram draws plain-carbon Fe-Fe3C boundaries as reference and overlays the alloy's own Ae3/Ae1 computed by the model. For 4140 the model's Ae3 (771 degC) sits about 20 degC below the handbook value, so the dashed overlay visibly departs from the grey line. That gap is a real limitation of the critical-temperature coefficients, not a plotting error.
- Quenchant h(T) tables are generic, not measured for a specific oil or polymer.
- No carburizing, residual stress or distortion solver. The crack-risk index is a heuristic.
- Low-hardenability grades at large sections are pessimistic: AISI 1045 in oil at 75-100 mm returns the 20 HRC floor, where a real bar would still show a ferrite-pearlite core above that. The Report tab prints per-grade Jominy error so the size of this effect is visible rather than hidden.
- The radial hardness profile can show a slightly harder core than mid-radius for some alloy steels because of the kinetics/thermal-history interaction. Treat the profile as a trend.
- Not validated for CQI-9 or AMS 2759. Confirm with measured hardness (ASTM E18).

## References

1. Koistinen & Marburger (1959), Acta Metallurgica 7(1), 59-60.
2. Maynier, Dollet, Bastien (1978), hardenability / phase-hardness equations.
3. ASTM A255 (Jominy test) and ASTM E140 (hardness conversion).
4. ASM Handbook Vol. 4A/4D, Heat Treating of Steels.
