"""Fe-Fe3C phase diagram tab for QuenchIQ.

Draws the plain-carbon metastable boundaries as a reference backdrop, then overlays
this alloy's own critical temperatures (Ae3, Ae1, Bs, Ms) taken from the coupled
model, so the user can see where their austenitizing point sits and how far the
alloy lines have been pushed by Cr, Mn, Ni and Mo.
"""
import numpy as np
import plotly.graph_objects as go

# ----------------------------------------------------------------------------
# Plain-carbon Fe-Fe3C boundaries (metastable system, wt% C vs degC)
# ----------------------------------------------------------------------------
A3 = [(0.00, 912), (0.10, 876), (0.20, 855), (0.30, 823),
      (0.40, 790), (0.50, 768), (0.60, 748), (0.70, 733), (0.76, 727)]
ACM = [(0.76, 727), (0.90, 752), (1.10, 808), (1.30, 866),
       (1.50, 920), (1.70, 978), (1.90, 1038), (2.14, 1147)]
SOLVUS = [(0.004, 400), (0.008, 500), (0.013, 620), (0.018, 690), (0.022, 727)]

T_A1 = 727.0
T_EUTECTOID = 727.0
C_EUTECTOID = 0.76
C_MAX_SOLUBILITY = 2.14
C_ALPHA_727 = 0.022
T_LIMIT_TOP = 1250.0
T_LIMIT_BOTTOM = 320.0
C_LIMIT_RIGHT = 2.30

# Palette (matches the app's slate/cyan theme)
C_GREY = "#94a3b8"
C_AUST = "#38bdf8"
C_FERRITE = "#4ade80"
C_CEIL = "#f472b6"
C_AE3 = "#fbbf24"
C_AE1 = "#fb923c"
C_BS = "#34d399"
C_MS = "#c084fc"


def _xy(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return xs, ys


def _interp(points, x):
    xs, ys = _xy(points)
    return float(np.interp(x, xs, ys))


def plot_phase_diagram(carbon, T_aust, crit, grade_name="steel", di_inch=None):
    """Return a Plotly figure: Fe-Fe3C diagram with this alloy's critical lines."""
    carbon = float(carbon)
    T_aust = float(T_aust)
    Ae3 = float(crit.get("Ae3", 780.0))
    Ae1 = float(crit.get("Ae1", 730.0))
    Bs = float(crit.get("Bs", 500.0))
    Ms = float(crit.get("Ms", 330.0))

    fig = go.Figure()

    # ---------------- phase fields (soft fills, drawn first) ----------------
    # Austenite
    a3x, a3y = _xy(A3)
    acmx, acmy = _xy(ACM)
    fig.add_trace(go.Scatter(
        x=a3x + acmx + [C_LIMIT_RIGHT, 0.0],
        y=a3y + acmy + [T_LIMIT_TOP, T_LIMIT_TOP],
        fill="toself", fillcolor="rgba(56,189,248,0.09)",
        line=dict(width=0), hoverinfo="skip", showlegend=False))

    # alpha + gamma (the wedge between A3, A1 and the alpha boundary)
    fig.add_trace(go.Scatter(
        x=[0.0, C_EUTECTOID, C_ALPHA_727, 0.0],
        y=[912.0, T_A1, T_A1, 912.0],
        fill="toself", fillcolor="rgba(148,163,184,0.12)",
        line=dict(width=0), hoverinfo="skip", showlegend=False))

    # Ferrite (alpha) + pearlite
    fig.add_trace(go.Scatter(
        x=[C_ALPHA_727, C_EUTECTOID, C_EUTECTOID, 0.0, 0.004],
        y=[T_A1, T_A1, T_LIMIT_BOTTOM, T_LIMIT_BOTTOM, 400.0],
        fill="toself", fillcolor="rgba(74,222,128,0.10)",
        line=dict(width=0), hoverinfo="skip", showlegend=False))

    # Pearlite + cementite
    fig.add_trace(go.Scatter(
        x=[C_EUTECTOID, C_LIMIT_RIGHT, C_LIMIT_RIGHT, C_EUTECTOID],
        y=[T_A1, T_A1, T_LIMIT_BOTTOM, T_LIMIT_BOTTOM],
        fill="toself", fillcolor="rgba(244,114,182,0.10)",
        line=dict(width=0), hoverinfo="skip", showlegend=False))

    # gamma + cementite (right of Acm)
    fig.add_trace(go.Scatter(
        x=acmx + [C_LIMIT_RIGHT, C_MAX_SOLUBILITY],
        y=acmy + [T_LIMIT_TOP, 1147.0],
        fill="toself", fillcolor="rgba(192,132,252,0.10)",
        line=dict(width=0), hoverinfo="skip", showlegend=False))

    # ---------------- plain-carbon boundaries ----------------
    fig.add_trace(go.Scatter(
        x=a3x, y=a3y, mode="lines", name="A3 (plain carbon)",
        line=dict(color=C_GREY, width=2.2),
        hovertemplate="A3<br>%{x:.2f} wt%% C<br>%{y:.0f} °C<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=acmx, y=acmy, mode="lines", name="Acm (plain carbon)",
        line=dict(color=C_GREY, width=2.2),
        hovertemplate="Acm<br>%{x:.2f} wt%% C<br>%{y:.0f} °C<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=[0.0, C_LIMIT_RIGHT], y=[T_A1, T_A1], mode="lines",
        name="A1 = 727 °C",
        line=dict(color="#cbd5e1", width=1.6, dash="dot"),
        hovertemplate="A1 (eutectoid) 727 °C<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=_xy(SOLVUS)[0], y=_xy(SOLVUS)[1], mode="lines",
        name="Ferrite solvus",
        line=dict(color=C_FERRITE, width=1.6, dash="dot"),
        hovertemplate="alpha solvus<br>%{x:.3f} wt%% C<extra></extra>"))

    # ---------------- this alloy's critical temperatures ----------------
    fig.add_trace(go.Scatter(
        x=[0.0, carbon], y=[Ae3, Ae3], mode="lines",
        name=f"Ae3 of {grade_name} ({Ae3:.0f} °C)",
        line=dict(color=C_AE3, width=2.0, dash="dash"),
        hovertemplate=f"Ae3 = {Ae3:.0f} °C<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=[0.0, carbon], y=[Ae1, Ae1], mode="lines",
        name=f"Ae1 of {grade_name} ({Ae1:.0f} °C)",
        line=dict(color=C_AE1, width=2.0, dash="dash"),
        hovertemplate=f"Ae1 = {Ae1:.0f} °C<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=[0.0, carbon], y=[Bs, Bs], mode="lines",
        name=f"Bs of {grade_name} ({Bs:.0f} °C)",
        line=dict(color=C_BS, width=1.8, dash="dashdot"),
        hovertemplate=f"Bs = {Bs:.0f} °C<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=[0.0, carbon], y=[Ms, Ms], mode="lines",
        name=f"Ms of {grade_name} ({Ms:.0f} °C)",
        line=dict(color=C_MS, width=1.8, dash="dot"),
        hovertemplate=f"Ms = {Ms:.0f} °C<extra></extra>"))

    # ---------------- quench path ----------------
    fig.add_trace(go.Scatter(
        x=[carbon, carbon], y=[T_aust, Ms], mode="lines",
        name="Quench path (fast cool)",
        line=dict(color="#f87171", width=2.0, dash="dash"),
        hovertemplate="quench path<extra></extra>"))
    fig.add_annotation(
        x=carbon, y=Ms, ax=carbon, ay=T_aust,
        xref="x", yref="y", axref="x", ayref="y",
        showarrow=True, arrowhead=3, arrowsize=1.4, arrowwidth=2,
        arrowcolor="#f87171", text="")

    # austenitizing point
    fig.add_trace(go.Scatter(
        x=[carbon], y=[T_aust], mode="markers+text",
        marker=dict(symbol="star", size=16, color=C_AUST,
                    line=dict(color="#e2e8f0", width=1)),
        text=[f"{grade_name} @ {T_aust:.0f} °C"],
        textposition="middle right",
        textfont=dict(size=12, color="#e2e8f0"),
        name=f"Austenitizing point ({carbon:.2f} wt% C)",
        hovertemplate=("%{x:.2f} wt%% C<br>%{y:.0f} °C<extra>"
                       "austenitizing point</extra>")))

    # thin guide at the alloy composition so the Ae3/Ae1/A1 readings line up
    fig.add_shape(type="line", x0=carbon, x1=carbon, y0=T_LIMIT_BOTTOM, y1=T_LIMIT_TOP,
                  line=dict(color="rgba(56,189,248,0.25)", width=1), layer="below")

    # shaded carbon window the app can simulate
    fig.add_shape(type="rect", x0=0.15, x1=0.80, y0=T_LIMIT_BOTTOM, y1=T_LIMIT_TOP,
                  fillcolor="rgba(148,163,184,0.07)",
                  line=dict(color="rgba(148,163,184,0.35)", width=1, dash="dot"),
                  layer="below")

    # ---------------- annotations ----------------
    fully = T_aust > Ae3 + 20.0
    fig.add_annotation(
        x=0.04, y=T_LIMIT_TOP - 35,
        text=("● fully austenitized at this temperature"
              if fully else
              "● below Ae3 + 20 °C: incomplete austenitization"),
        showarrow=False, xanchor="left", align="left",
        font=dict(size=12, color="#4ade80" if fully else "#f87171"))

    fig.add_annotation(x=1.70, y=1095, text="Austenite (γ)",
                       showarrow=False, font=dict(size=14, color="#7dd3fc"))
    fig.add_annotation(x=1.78, y=800, text="γ + Fe₃C",
                       showarrow=False, font=dict(size=12, color="#e9d5ff"))
    fig.add_annotation(x=0.10, y=800, text="α + γ",
                       showarrow=False, font=dict(size=11, color="#cbd5e1"))
    fig.add_annotation(x=0.36, y=520, text="Ferrite (α) + Pearlite",
                       showarrow=False, font=dict(size=12, color="#86efac"))
    fig.add_annotation(x=1.42, y=520, text="Pearlite + Cementite (Fe₃C)",
                       showarrow=False, font=dict(size=12, color="#f9a8d4"))

    # eutectoid and solubility limits
    fig.add_annotation(x=1.02, y=640, text=f"eutectoid: {C_EUTECTOID} wt% C<br>pearlite forms at 727 °C",
                       showarrow=True, arrowhead=2, arrowcolor="#cbd5e1",
                       ax=-95, ay=95, font=dict(size=10, color="#cbd5e1"))
    fig.add_annotation(x=0.30, y=688, text=f"α solvus {C_ALPHA_727} wt% C",
                       showarrow=False, xanchor="left",
                       font=dict(size=9, color=C_FERRITE))
    fig.add_annotation(x=2.26, y=1105, text=f"{C_MAX_SOLUBILITY} wt% C",
                       showarrow=False, xanchor="right",
                       font=dict(size=10, color="#94a3b8"))

    # alloy values panel (compact, bottom-right, clear of the phase labels)
    di_txt = f" · DI {di_inch:.2f} in" if di_inch is not None else ""
    fig.add_annotation(
        x=0.985, y=0.025, xref="paper", yref="paper",
        xanchor="right", yanchor="bottom", align="right", showarrow=False,
        bordercolor="#334155", borderwidth=1, bgcolor="rgba(15,23,42,0.92)",
        borderpad=6,
        font=dict(size=10, family="monospace", color="#cbd5e1"),
        text=(f"Ae3 {Ae3:.0f} · Ae1 {Ae1:.0f} · Bs {Bs:.0f} · Ms {Ms:.0f} °C<br>"
              f"C {carbon:.2f} wt%{di_txt}"))

    # ---------------- layout ----------------
    fig.update_layout(
        title=dict(
            text=(f"Fe-Fe<sub>3</sub>C phase diagram — {grade_name} at "
                  f"{carbon:.2f} wt% C"),
            font=dict(size=16)),
        template="plotly_dark",
        height=620,
        margin=dict(l=70, r=30, t=70, b=120),
        xaxis=dict(title="Carbon content (wt%)", range=[0, C_LIMIT_RIGHT],
                   tick0=0, dtick=0.5, showgrid=True,
                   gridcolor="rgba(148,163,184,0.15)", zeroline=False),
        yaxis=dict(title="Temperature (°C)",
                   range=[T_LIMIT_BOTTOM, T_LIMIT_TOP],
                   tick0=400, dtick=100, showgrid=True,
                   gridcolor="rgba(148,163,184,0.15)", zeroline=False),
        legend=dict(orientation="h", yanchor="top", y=-0.18,
                    xanchor="left", x=0, font=dict(size=11)),
        hovermode="closest",
        plot_bgcolor="rgba(8,10,15,0.35)",
    )
    return fig
