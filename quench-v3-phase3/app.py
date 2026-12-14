import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from thermal_solver_1d import recommended_sim_time
from phase_diagram import plot_phase_diagram
from metallurgy_solver_1d import (
    calculate_pags,
    calculate_critical_temps,
    run_coupled_quench_simulation,
    predict_radial_hardness,
)
from jominy_calibration import (
    calculate_ideal_diameter_DI,
    predict_jominy_curve,
    validate_and_calibrate_grade,
)
from industrial_features import (
    INDUSTRIAL_PRESETS,
    AISI_TOLERANCE_BANDS,
    check_calibration_envelope,
    calculate_tempered_hardness,
    assess_quench_cracking_flag,
    compute_uncertainty_band,
    generate_compliance_report,
)
from design_search import design_search

st.set_page_config(
    page_title="QuenchIQ — Quench & Temper Simulator",
    layout="wide"
)

st.markdown("""
    <style>
    div[data-testid="stMetric"] {
        background-color: #1e293b !important;
        border: 1px solid #334155 !important;
        border-left: 4px solid #38bdf8 !important;
        padding: 12px 16px !important;
        border-radius: 8px !important;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.25) !important;
    }
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] > div {
        font-size: 1.5rem !important;
        font-weight: 700 !important;
        color: #38bdf8 !important;
    }
    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] p,
    [data-testid="stMetricLabel"] label,
    [data-testid="stMetricLabel"] span {
        font-size: 0.85rem !important;
        color: #cbd5e1 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.04em !important;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background-color: #1e293b;
        border-radius: 6px 6px 0px 0px;
        padding: 8px 18px;
        color: #cbd5e1;
        border: 1px solid #334155;
    }
    .stTabs [aria-selected="true"] {
        background-color: #0284c7;
        color: white;
        font-weight: bold;
        border-color: #38bdf8;
    }
    </style>
""", unsafe_allow_html=True)

st.title("QuenchIQ — Quench & Temper Simulator")
st.caption("Coupled 1D radial finite-difference solver | JMAK/Scheil + Koistinen-Marburger kinetics | ASTM A255 & E140")
st.info(
    "Screening model, not a certified design tool. Against supplied benchmarks attributed to SAE J1268 / ASTM A255 "
    "and Lamont (ASM Vol. 4): Jominy RMSE 3.1 HRC (26 points), radial-solver bar core RMSE 6.9 HRC "
    "(7 points, only 2 inside range; 12-point hold-out MAE 6.7 HRC). Tempering (Grange-Baughman form, baseline fitted to the supplied ASM Vol. 4 "
    "and producer curves): max error 2.2 HRC on the fitting data. Verify with measured hardness (ASTM E18)."
)

# =====================================================================
# SIDEBAR: INDUSTRIAL PRESETS + INTERACTIVE SLIDERS
# =====================================================================
st.sidebar.header("0. Industrial Recipe Presets")
selected_preset_name = st.sidebar.selectbox(
    "Load ASM Application Recipe",
    list(INDUSTRIAL_PRESETS.keys()),
    index=0
)
preset = INDUSTRIAL_PRESETS[selected_preset_name]
is_preset = preset is not None

grade_list = list(AISI_TOLERANCE_BANDS.keys())
default_grade_idx = grade_list.index(preset["grade"]) if is_preset else 0

st.sidebar.header("1. Material & Chemistry")
grade = st.sidebar.selectbox("Select Alloy Grade", grade_list, index=default_grade_idx, disabled=is_preset)
chem_mode = st.sidebar.radio(
    "Chemistry Specification",
    ("Nominal", "Custom Composition"),
    index=0,
    disabled=is_preset
)

if is_preset:
    chem_mode = "Nominal"

default_comp = AISI_TOLERANCE_BANDS[grade]["nom"]
if chem_mode == "Custom Composition" and not is_preset:
    c_val = st.sidebar.slider("Carbon (C %)", 0.15, 0.80, float(default_comp["C"]), 0.01)
    mn_val = st.sidebar.slider("Manganese (Mn %)", 0.30, 1.80, float(default_comp["Mn"]), 0.05)
    si_val = st.sidebar.slider("Silicon (Si %)", 0.10, 1.00, float(default_comp["Si"]), 0.05)
    cr_val = st.sidebar.slider("Chromium (Cr %)", 0.00, 2.50, float(default_comp["Cr"]), 0.05)
    ni_val = st.sidebar.slider("Nickel (Ni %)", 0.00, 3.50, float(default_comp["Ni"]), 0.05)
    mo_val = st.sidebar.slider("Molybdenum (Mo %)", 0.00, 1.00, float(default_comp["Mo"]), 0.05)
    comp = {'C': c_val, 'Mn': mn_val, 'Si': si_val, 'Cr': cr_val, 'Ni': ni_val, 'Mo': mo_val}
else:
    comp = default_comp.copy()

st.sidebar.header("2. Geometry & Austenitizing")
dia_mm = st.sidebar.slider("Bar Diameter (mm)", 10.0, 150.0, float(preset["dia_mm"]) if is_preset else 50.0, 5.0)
T_aust = st.sidebar.slider("Austenitizing Temp (°C)", 760.0, 950.0, float(preset["T_aust"]) if is_preset else 850.0, 5.0)
soak_min = st.sidebar.slider("Soak Time (minutes)", 10.0, 120.0, float(preset["soak_min"]) if is_preset else 30.0, 5.0)

st.sidebar.header("3. Quenching Parameters")
media_list = ("oil", "polymer", "water")
default_med_idx = media_list.index(preset["medium"]) if is_preset else 0
medium = st.sidebar.selectbox("Quench Medium", media_list, index=default_med_idx)
agitation = st.sidebar.slider("Agitation Intensity", 0.5, 2.0, float(preset["agitation"]) if is_preset else 1.0, 0.1)
T_fluid = st.sidebar.slider("Bath Temperature (°C)", 20.0, 80.0, float(preset["T_fluid"]) if is_preset else 30.0, 5.0)

st.sidebar.header("4. Tempering Cycle")
apply_temper = st.sidebar.checkbox("Enable Post-Quench Tempering", value=bool(preset["apply_temper"]) if is_preset else True)
T_temper = st.sidebar.slider("Tempering Temp (°C)", 150.0, 680.0, float(preset["T_temper"]) if is_preset else 520.0, 10.0, disabled=not apply_temper)
t_temper = st.sidebar.slider("Tempering Time (hours)", 0.5, 8.0, float(preset["t_temper"]) if is_preset else 2.0, 0.5, disabled=not apply_temper)

if is_preset and any(preset[k] != v for k, v in (("dia_mm", dia_mm), ("T_aust", T_aust), ("soak_min", soak_min),
        ("medium", medium), ("agitation", agitation), ("T_fluid", T_fluid), ("apply_temper", apply_temper),
        ("T_temper", T_temper), ("t_temper", t_temper))):
    st.sidebar.warning("Settings have been changed from the selected preset.")

# =====================================================================
# ENVELOPE & AUSTENITIZATION GUARDS
# =====================================================================
env_warnings = check_calibration_envelope(comp, dia_mm)
for w_msg in env_warnings:
    st.warning(f"Calibration envelope notice: {w_msg}")

d_gamma_pre, _ = calculate_pags(T_aust, soak_min)
crit_pre = calculate_critical_temps(comp, d_gamma_pre)
min_aust_temp = crit_pre["Ae3"] + 20.0

if T_aust < min_aust_temp:
    st.error(
        f"Incomplete austenitization: selected temperature ({T_aust:.0f} °C) is below Ae3 + 20 °C "
        f"({min_aust_temp:.0f} °C, where Ae3 = {crit_pre['Ae3']:.0f} °C). "
        "Increase the austenitizing temperature to run the quench model."
    )
    st.stop()

# =====================================================================
# RUN COUPLED SIMULATION + FAST MONTE CARLO UNCERTAINTY BAND
# =====================================================================
radius_m = (dia_mm / 2.0) / 1000.0
sim_time = recommended_sim_time(dia_mm, medium, agitation)
dt_sim = max(0.05, sim_time / 1500.0)

@st.cache_data(show_spinner="Running coupled simulation & p10-p90 uncertainty analysis...")
def run_full_analysis(grade_name, comp_items, chem_mode, dia_mm, T_aust, soak_min, medium, agitation, T_fluid,
                      apply_temper, T_temper, t_temper, sim_time, dt_sim):
    comp = dict(comp_items)
    radius_m = (dia_mm / 2.0) / 1000.0
    d_gamma, astm_G, crit, t_arr, r_arr, T_hist, phases = run_coupled_quench_simulation(
        radius_m=radius_m, T_aust_C=T_aust, soak_time_min=soak_min,
        T_fluid=T_fluid, medium=medium, agitation=agitation,
        comp=comp, total_time=sim_time, dt=dt_sim, n_nodes=31
    )
    DI_inch, DI_mm = calculate_ideal_diameter_DI(comp, astm_G)
    hrc_aq = predict_radial_hardness(t_arr, T_hist, phases, comp)
    if apply_temper:
        hrc_final, hjp = calculate_tempered_hardness(hrc_aq, phases, comp, T_temper_C=T_temper, time_hours=t_temper)
    else:
        hrc_final, hjp = hrc_aq.copy(), 0.0
    flag_data = assess_quench_cracking_flag(t_arr, T_hist, phases, comp, dia_mm, medium=medium, agitation=agitation)
    jominy = predict_jominy_curve(comp, T_aust_C=T_aust, soak_time_min=soak_min)
    unc_data = compute_uncertainty_band(
        grade_name, comp, chem_mode, radius_m=radius_m, medium=medium, T_aust_C=T_aust,
        soak_min=soak_min, agitation=agitation, T_fluid=T_fluid,
        apply_temper=apply_temper, T_temper=T_temper, t_temper=t_temper, n_samples=10
    )
    return d_gamma, astm_G, crit, DI_inch, DI_mm, t_arr, r_arr, T_hist, phases, hrc_aq, hrc_final, hjp, flag_data, jominy, unc_data

(d_gamma, astm_G, crit, DI_inch, DI_mm, t_arr, r_arr, T_hist, phases,
 hrc_aq, hrc_final, hjp, flag_data, jominy_data, unc_data) = run_full_analysis(
    grade, tuple(sorted(comp.items())), chem_mode, dia_mm, T_aust, soak_min, medium, agitation, T_fluid,
    apply_temper, T_temper, t_temper, sim_time, dt_sim,
)
r_mm = r_arr * 1000.0
if T_hist[-1, 0] > 200.0:
    st.warning(f"Core is still {T_hist[-1, 0]:.0f} °C at the end of the simulated window; increase simulation time for full transformation.")

if float(hrc_final.min()) <= 20.5:
    st.warning("ASTM E140 lower bound reached: one or more radial nodes hit the ≤ 20 HRC conversion floor (soft ferrite/pearlite below Rockwell C scale).")

# =====================================================================
# TOP KPI CARDS WITH p10-p90 UNCERTAINTY INTERVALS
# =====================================================================
col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    surf_disp = "≤ 20.0 HRC" if hrc_final[-1] <= 20.05 else f"{hrc_final[-1]:.1f} HRC"
    st.metric("Surface Hardness", surf_disp)
    st.caption(f"p10–p90: {unc_data['fin_p10'][-1]:.1f}–{unc_data['fin_p90'][-1]:.1f} HRC | AQ: {hrc_aq[-1]:.1f}")
with col2:
    core_disp = "≤ 20.0 HRC" if hrc_final[0] <= 20.05 else f"{hrc_final[0]:.1f} HRC"
    st.metric("Core Hardness", core_disp)
    st.caption(f"p10–p90: {unc_data['fin_p10'][0]:.1f}–{unc_data['fin_p90'][0]:.1f} HRC | AQ: {hrc_aq[0]:.1f}")
with col3:
    st.metric("Ideal Diameter (DI)", f"{DI_inch:.2f} in")
    st.caption(f"{DI_mm:.1f} mm (ASTM A255)")
with col4:
    st.metric("Ms Temperature", f"{crit['Ms']:.0f} °C")
    st.caption(f"PAGS: {d_gamma:.1f} µm (G={astm_G:.1f})")
with col5:
    st.metric("Max Thermal Gradient", f"{flag_data['max_delta_T_C']:.0f} °C")
    st.caption(f"Peak at t = {flag_data['time_max_dT_s']:.1f} s")

if flag_data["is_flagged"]:
    st.warning(flag_data["message"])
else:
    st.info(flag_data["message"])

# =====================================================================
# PHYSICS EXPLANATION EXPANDER
# =====================================================================
def _cooling_rate_700(node_idx):
    T_col = T_hist[:, node_idx]
    idx = int(np.argmin(np.abs(T_col - 700.0)))
    if 0 < idx < len(t_arr) - 1:
        return float((T_col[idx - 1] - T_col[idx + 1]) / (t_arr[idx + 1] - t_arr[idx - 1]))
    return 0.0

with st.expander("Why did the model predict these values? (Physics Breakdown)"):
    cr_surf = _cooling_rate_700(-1)
    cr_core = _cooling_rate_700(0)
    core_m = float(phases['X_martensite'].item(0)) * 100.0
    core_b = float(phases['X_bainite'].item(0)) * 100.0
    core_fp = float(phases['X_fp'].item(0)) * 100.0
    surf_m = float(phases['X_martensite'].item(-1)) * 100.0
    surf_b = float(phases['X_bainite'].item(-1)) * 100.0
    surf_fp = float(phases['X_fp'].item(-1)) * 100.0

    exp_c1, exp_c2, exp_c3 = st.columns(3)
    with exp_c1:
        st.markdown("**1. Cooling Rate at 700 °C**")
        st.write(f"- Surface: **{cr_surf:.1f} °C/s**")
        st.write(f"- Core: **{cr_core:.1f} °C/s**")
        st.write(f"- Grossmann H: **{flag_data['grossmann_H']:.2f}** ({medium})")
        st.caption(
            f"Transformation kinetics are scaled by this alloy's own ideal diameter "
            f"(DI {phases['DI_inch']:.2f} in, factor {phases['kine_scale']:.2f} on the incubation time), "
            "so the CCT behaviour agrees with the hardenability reported above."
        )
    with exp_c2:
        st.markdown("**2. Surface Microstructure**")
        st.write(f"- Martensite: **{surf_m:.1f}%**")
        st.write(f"- Bainite: **{surf_b:.1f}%**")
        st.write(f"- Ferrite + Pearlite: **{surf_fp:.1f}%**")
    with exp_c3:
        st.markdown("**3. Core Microstructure**")
        st.write(f"- Martensite: **{core_m:.1f}%**")
        st.write(f"- Bainite: **{core_b:.1f}%**")
        st.write(f"- Ferrite + Pearlite: **{core_fp:.1f}%**")

# =====================================================================
# INTERACTIVE CHARTS (4 CLEAN TABS)
# =====================================================================
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs((
    "Cooling",
    "Phase diagram",
    "Hardness profile",
    "Microstructure",
    "Report",
    "Design search"
))

with tab1:
    fig_cool = go.Figure()
    fig_cool.add_trace(go.Scatter(x=t_arr, y=T_hist[:, -1], mode="lines", name="Surface (R)", line=dict(color="#38bdf8", width=2.5)))
    fig_cool.add_trace(go.Scatter(x=t_arr, y=T_hist[:, len(r_arr)//2], mode="lines", name="Mid-Radius (R/2)", line=dict(color="#fbbf24", width=2)))
    fig_cool.add_trace(go.Scatter(x=t_arr, y=T_hist[:, 0], mode="lines", name="Core (r=0)", line=dict(color="#f87171", width=2.5)))
    fig_cool.add_hline(y=crit["Ms"], line_dash="dash", line_color="#c084fc", annotation_text=f"Ms = {crit['Ms']:.0f}°C")
    fig_cool.update_layout(
        title="Surface-to-Core Temperature History (1D Radial Crank-Nicolson)",
        xaxis_title="Time (seconds)",
        yaxis_title="Temperature (°C)",
        template="plotly_dark",
        height=450
    )
    st.plotly_chart(fig_cool, width='stretch')
with tab2:
    fig_phase_diag = plot_phase_diagram(
        carbon=float(comp["C"]),
        T_aust=float(T_aust),
        crit=crit,
        grade_name=grade,
        di_inch=float(DI_inch),
    )
    st.plotly_chart(fig_phase_diag, width='stretch')
    st.caption(
        "Grey lines are the plain-carbon Fe-Fe3C metastable boundaries. Dashed and dotted "
        "lines are this alloy's own Ae3, Ae1, Bs and Ms from the model; they sit away from the "
        "grey lines because Cr, Mn, Ni and Mo are austenite stabilisers. The star is the "
        "austenitizing point and the red arrow is the quench path down to Ms. "
        "The shaded column marks the 0.15-0.80 wt% C range this app accepts."
    )
    st.caption(
        "Provenance: Ae3/Ae1/Ms come from Andrews-type fits that omit the Cr and Cu terms. "
        "For medium-carbon Cr-Mo grades such as AISI 4140 the model's Ae3 lands about 20 °C below the "
        "handbook Ac3 (about 790 °C), which is why the dashed overlay sits visibly off the grey line. "
        "The same values are used everywhere else in the app, including the austenitization guard, so "
        "the deviation is at least self-consistent; it is a limitation of the correlation, not of this chart."
    )

with tab3:
    view_mode = st.radio(
        "Display View",
        ("1D Radial Profile (U-Curve)", "2D Circular Cross-Section"),
        horizontal=True
    )

    if apply_temper:
        state_options = ("Final (After Tempering)", "As-Quenched (Before Tempering)")
    else:
        state_options = ("As-Quenched",)

    selected_state = st.radio("Hardness State", state_options, horizontal=True)
    is_final_state = selected_state.startswith("Final")
    active_hrc = hrc_final if is_final_state else hrc_aq
    band_p10 = unc_data["fin_p10"] if is_final_state else unc_data["aq_p10"]
    band_p90 = unc_data["fin_p90"] if is_final_state else unc_data["aq_p90"]

    if view_mode == "1D Radial Profile (U-Curve)":
        fig_hrc = go.Figure()

        fig_hrc.add_trace(go.Scatter(
            x=r_mm, y=band_p90, mode="lines", name="p90 Upper Bound",
            line=dict(color="rgba(56,189,248,0.25)", dash="dot")
        ))
        fig_hrc.add_trace(go.Scatter(
            x=r_mm, y=band_p10, mode="lines", name="p10–p90 Uncertainty Band",
            fill="tonexty", fillcolor="rgba(56,189,248,0.16)",
            line=dict(color="rgba(56,189,248,0.25)", dash="dot")
        ))

        fig_hrc.add_trace(go.Scatter(
            x=r_mm, y=hrc_aq, mode="lines+markers", name="As-Quenched (Nominal)",
            line=dict(color="#f87171", width=2.5)
        ))
        if apply_temper:
            fig_hrc.add_trace(go.Scatter(
                x=r_mm, y=hrc_final, mode="lines+markers", name=f"Tempered ({T_temper:.0f}°C Nominal)",
                line=dict(color="#34d399", width=3)
            ))

        fig_hrc.update_layout(
            title="Radial Hardness Profile with p10–p90 Uncertainty Band (0 mm = Core  --->  Surface)",
            xaxis_title="Radial Distance from Center (mm)",
            yaxis_title="Hardness (HRC)",
            yaxis=dict(range=(20, 68)),
            template="plotly_dark",
            height=450
        )
        st.plotly_chart(fig_hrc, width='stretch')
        st.caption(
            f"Shaded band shows p10–p90 spread across {unc_data['n_samples']} Monte Carlo runs "
            "(varying chemistry within specification tolerances and quenchant heat-transfer coefficient h(T) by ±25%)."
        )
    else:
        R_max = dia_mm / 2.0
        grid_res = 220
        x_lin = np.linspace(-R_max, R_max, grid_res)
        y_lin = np.linspace(-R_max, R_max, grid_res)
        X_grid, Y_grid = np.meshgrid(x_lin, y_lin)
        R_grid = np.sqrt(X_grid**2 + Y_grid**2)

        H_grid = np.interp(R_grid, r_mm, active_hrc)
        H_grid[R_grid > R_max] = np.nan

        fig_2d = go.Figure(data=go.Heatmap(
            x=x_lin,
            y=y_lin,
            z=H_grid,
            colorscale="Turbo",
            zmin=20,
            zmax=65,
            colorbar=dict(title="Hardness<br>(HRC)", ticksuffix=" HRC"),
            hovertemplate="X: %{x:.1f} mm<br>Y: %{y:.1f} mm<br>Hardness: %{z:.1f} HRC<extra></extra>"
        ))

        theta_c = np.linspace(0, 2 * np.pi, 200)
        fig_2d.add_trace(go.Scatter(
            x=R_max * np.cos(theta_c),
            y=R_max * np.sin(theta_c),
            mode="lines",
            line=dict(color="#f8fafc", width=2.5),
            showlegend=False,
            hoverinfo="skip"
        ))

        fig_2d.update_layout(
            title=f"{grade} ({dia_mm:.0f} mm Dia) — Cross-Section Hardness ({selected_state})",
            xaxis=dict(title="Width (mm)", range=(-R_max * 1.05, R_max * 1.05), showgrid=False, zeroline=False),
            yaxis=dict(title="Height (mm)", range=(-R_max * 1.05, R_max * 1.05), showgrid=False, zeroline=False),
            template="plotly_dark",
            width=520,
            height=520
        )
        _, col_sq, _ = st.columns((1, 2, 1))
        with col_sq:
            st.plotly_chart(fig_2d, width='content')

    drop_from_surface = active_hrc[-1] - float(active_hrc.min())
    if drop_from_surface <= 5.0:
        st.success(
            f"Through-hardened profile: minimum section hardness ({active_hrc.min():.1f} HRC) is within "
            f"{drop_from_surface:.1f} HRC of the surface ({active_hrc[-1]:.1f} HRC)."
        )
    else:
        st.info(
            f"Gradient-hardened profile: hardness drops by {drop_from_surface:.1f} HRC from surface "
            f"({active_hrc[-1]:.1f} HRC) to minimum section point ({active_hrc.min():.1f} HRC)."
        )

with tab4:
    fig_phase = go.Figure()
    fig_phase.add_trace(go.Scatter(x=r_mm, y=phases["X_martensite"]*100, stackgroup="one", name="Martensite (%)", line=dict(color="#38bdf8")))
    fig_phase.add_trace(go.Scatter(x=r_mm, y=phases["X_bainite"]*100, stackgroup="one", name="Bainite (%)", line=dict(color="#fbbf24")))
    fig_phase.add_trace(go.Scatter(x=r_mm, y=phases["X_fp"]*100, stackgroup="one", name="Ferrite + Pearlite (%)", line=dict(color="#f87171")))
    fig_phase.add_trace(go.Scatter(x=r_mm, y=phases["X_retained"]*100, stackgroup="one", name="Retained Austenite (%)", line=dict(color="#a78bfa")))
    fig_phase.update_layout(
        title="Radial Microstructure Distribution (Core to Surface)",
        xaxis_title="Radial Distance from Center (mm)",
        yaxis_title="Phase Fraction (%)",
        yaxis=dict(range=(0, 100)),
        template="plotly_dark",
        height=450
    )
    st.plotly_chart(fig_phase, width='stretch')

with tab5:
    st.subheader("ASTM A255 Jominy Hardenability & Benchmark Comparison")
    fig_jom = go.Figure()
    fig_jom.add_trace(go.Scatter(
        x=jominy_data["j_sixteenths"], y=jominy_data["HRC"], mode="lines+markers",
        name=f"Model Prediction ({grade}, DI={DI_inch:.2f}\")", line=dict(color="#38bdf8", width=3)
    ))

    if chem_mode == "Nominal" and grade in ("AISI 4140", "AISI 4340", "AISI 1045"):
        bench = validate_and_calibrate_grade(grade)
        hover_txt = [
            f"J{int(j)}: Measured {exp:.1f} HRC | Model {pred:.1f} HRC (Error: {err:+.1f} HRC)"
            for j, exp, pred, err in zip(bench["j_pos"], bench["exp_HRC"], bench["pred_HRC"], bench["residuals"])
        ]
        fig_jom.add_trace(go.Scatter(
            x=bench["j_pos"], y=bench["exp_HRC"], mode="markers",
            name=f"SAE J1268 / ASTM A255 points ({grade}, RMSE={bench['RMSE_HRC']:.1f} HRC)",
            marker=dict(color="#fbbf24", size=10, symbol="diamond"),
            text=hover_txt,
            hoverinfo="text"
        ))

    fig_jom.update_layout(
        title="ASTM A255 Jominy End-Quench Hardenability Curve",
        xaxis_title="Distance from Quenched End (1/16 inch)",
        yaxis_title="Hardness (HRC)",
        yaxis=dict(range=(15, 68)),
        template="plotly_dark",
        height=420
    )
    st.plotly_chart(fig_jom, width='stretch')

    with st.expander("How good is this fit? Per-grade error, stated plainly"):
        _rows = []
        for _g in ("AISI 4340", "AISI 1045", "AISI 4140"):
            _b = validate_and_calibrate_grade(_g)
            _rows.append((_g, _b["RMSE_HRC"], _b["max_abs_error"], _b["DI_inch"]))
        st.markdown(
            "| Grade | DI (in) | RMSE (HRC) | Worst point (HRC) |\n"
            "|---|---|---|---|\n"
            + "\n".join(f"| {g} | {d:.2f} | {r:.1f} | {m:.1f} |" for g, r, m, d in _rows)
        )
        st.caption(
            "Three grades are compared, and not equally well: AISI 1045 is the weak case."
            " Quote the per-grade number, not the average, and do not "
            "extrapolate to grades outside this table."
        )

    st.subheader("Simulation Summary Report")
    report_str = generate_compliance_report(
        grade, dia_mm, medium, T_aust, soak_min,
        T_temper if apply_temper else 25.0,
        t_temper if apply_temper else 0.0,
        hrc_aq, hrc_final, flag_data, DI_inch, unc_data=unc_data
    )
    st.text_area("Run summary (educational screening estimate)", report_str, height=360)
    st.download_button(
        label="Download Run Summary (.txt)",
        data=report_str,
        file_name=f"QuenchIQ_Run_{grade.replace(' ', '_')}.txt",
        mime="text/plain"
    )

    st.subheader("Physics, Scope & Known Limitations")
    st.markdown(
        r"""
* **Coupled 1D radial solver.** Crank-Nicolson finite differences with temperature-dependent $k(T)$, $c_p(T)$, and step-coupled transformation latent heat feedback.
* **Uncertainty quantification.** Monte Carlo ensemble ($n = 10$) propagating AISI chemistry specification bands and $\pm 25\%$ quenchant heat-transfer coefficient $h(T)$ variation into $p_{10}\text{–}p_{90}$ hardness bounds.
* **Kinetics.** Ferrite/pearlite and bainite use JMAK + Scheil additivity, with incubation times scaled by the alloy's Grossmann DI so CCT behaviour matches the hardenability reported; martensite uses Koistinen-Marburger kinetics.
* **Jominy / DI.** DI follows ASTM A255 multiplying factors with a carbon base-diameter curve peaking near 0.80 wt% C.
* **Known limits.** Plain-carbon and low-alloy steels only (fitted to 1045, 4140, 4340; Jominy RMSE 3.1 HRC, max error 9.4 HRC). No carburizing, no residual stress/distortion FEM. Not validated for CQI-9 or AMS 2759.
        """
    )

with tab6:
    st.subheader("Find a grade, quenchant and tempering temperature")
    target = st.slider("Target core hardness (HRC)", 25, 55, 35)
    st.caption(f"Uses the {dia_mm:.0f} mm diameter and other sidebar settings, nominal chemistry, 2 h temper.")
    if st.button("Search"):
        rows = design_search(target, dia_mm, T_aust, soak_min, agitation, T_fluid)
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True)
        else:
            st.info("No combination reaches this core hardness with a 150-680 °C temper.")
