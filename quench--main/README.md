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

## What is verified

- Thermal solver vs the analytic infinite-cylinder solution (core temperature within 1 degC).
- HV to HRC follows the ASTM E140 table.
- Phase fractions sum to 100% and the core finishes cooling inside the simulated window.
- Hardness never exceeds the carbon-controlled martensite ceiling; Jominy curves never rise with distance.
- DI falls in handbook ranges (1045 ~0.9 in, 4140 ~4.3 in, 4340 ~5.6 in).
- Jominy fit error against the 3 benchmark grades is computed live and shown in the UI: overall RMSE 3.9 HRC over 27 points (AISI 4340 0.7, AISI 1045 2.4, AISI 4140 6.3). AISI 4140 is the weak spot, not a typo.

## Model behaviour worth knowing

- Transformation kinetics for ferrite/pearlite and bainite are scaled by the alloy's own Grossmann ideal
  diameter (`HARDENABILITY_EXPONENT` in `metallurgy_solver_1d.py`). This keeps the CCT behaviour consistent
  with the DI the app reports: 4140 at 50 mm in oil hardens through (DI ~5.5 in), while 150 mm does not.
- The headline run uses a 1500-step time discretisation; a 6000-step reference changes the radial hardness
  by less than 0.05 HRC.
- Critical temperatures use Andrews-type correlations without the Cr and Cu terms. For 4140 the model's
  Ae3 (771 degC) is about 20 degC below the handbook Ac3 (~790 degC). The value is used consistently
  throughout, including the austenitization guard.

## Known limitations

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
