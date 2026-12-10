"""Interactive Fe-Fe3C (metastable) phase diagram with the selected alloy overlaid.

The textbook lines are plain-carbon boundaries. The alloy's own Ae3 / Ae1 / Ms,
which come from calculate_critical_temps(), are drawn on top so the shift caused by
Cr / Ni / Mo / Mn is visible next to the carbon-only reference.

Plain carbon knots: A3 and Acm are slightly curved, so each is a short polyline
rather than a straight line between the two end points.
"""

import numpy as np
import plotly.graph_objects as go

# Plain-carbon metastable boundaries (wt% C, degC)
A3_C = np.array([0.00, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.76])
A3_T = np.array([912.0, 876.0, 855.0, 823.0, 790.0, 768.0, 748.0, 733.0, 727.0])

ACM_C = np.array([0.76, 1.00, 1.20, 1.50, 1.80, 2.00, 2.14])
ACM_T = np.array([727.0, 775.0, 830.0, 905.0, 1000.0, 1075.0, 1147.0])

# Ferrite solvus: 0.022 wt% C at 727 C falling almost to zero at room temperature
SOLVUS_C = np.array([0.000, 0.002, 0.008, 0.015, 0.022])
SOLVUS_T = np.array([400.0, 500.0, 600.0, 675.0, 727.0])

EUTECTOID_C = 0.76
EUTECTOID_T = 727.0
MAX_C = 2.14


def plot_phase_diagram(carbon, T_aust, crit, grade_name=""):
    """Return a Plotly figure of the Fe-Fe3C diagram with this alloy and its quench path.

    carbon  : wt% C of the selected grade (float)
    T_aust  : austenitizing temperature in degC (float)
    crit    : dict with 'Ae3', 'Ae1' and 'Ms' for this alloy, degC
    """
    Ae3 = float(crit["Ae3"])
    Ae1 = float(crit["Ae1"])
    Ms = float(crit["Ms"])

    fig = go.Figure()

    line = dict(color="#94a3b8", width=2)

    # --- textbook plain-carbon boundaries -------------------------------
    fig.add_trace(go.Scatter(x=A3_C, y=A3_T, mode="lines", line=line,
                             name="A3 (plain carbon)", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=ACM_C, y=ACM_T, mode="lines", line=line,
                             name="Acm (plain carbon)", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[0.022, MAX_C], y=[EUTECTOID_T, EUTECTOID_T], mode="lines",
                             line=line, name="A1 = 727 C", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=SOLVUS_C, y=SOLVUS_T, mode="lines",
                             line=dict(color="#94a3b8", width=1.2),
                             name="Ferrite solvus", hoverinfo="skip"))

    # --- this alloy's own boundaries, shifted by Cr / Ni / Mo / Mn ------
    fig.add_trace(go.Scatter(x=[0.0, MAX_C], y=[Ae3, Ae3], mode="lines",
                             line=dict(color="#38bdf8", width=1.6, dash="dash"),
                             name=f"Ae3 of {grade_name or 'this alloy'} ({Ae3:.0f} C)"))
    fig.add_trace(go.Scatter(x=[0.0, MAX_C], y=[Ae1, Ae1], mode="lines",
                             line=dict(color="#fbbf24", width=1.6, dash="dash"),
                             name=f"Ae1 of {grade_name or 'this alloy'} ({Ae1:.0f} C)"))
    fig.add_trace(go.Scatter(x=[0.0, MAX_C], y=[Ms, Ms], mode="lines",
                             line=dict(color="#c084fc", width=2.2, dash="dot"),
                             name=f"Ms ({Ms:.0f} C)"))

    # --- region labels --------------------------------------------------
    labels = [
        (1.05, 960.0, "Austenite (γ)"),
        (1.55, 640.0, "Pearlite + Cementite (Fe3C)"),
        (0.38, 590.0, "Ferrite (α) + Pearlite"),
        (0.30, 800.0, "α + γ"),
    ]
    for x, y, txt in labels:
        fig.add_annotation(x=x, y=y, text=txt, showarrow=False,
                           font=dict(size=13, color="#cbd5e1"))

    # --- the carbon range this app can actually simulate -----------------
    fig.add_vrect(x0=0.15, x1=0.80, fillcolor="rgba(56,189,248,0.07)", line_width=0)

    # --- the alloy point and the quench path ----------------------------
    above = T_aust >= Ae3 + 20.0
    fig.add_trace(go.Scatter(x=[carbon], y=[T_aust], mode="markers+text",
                             marker=dict(color="#f87171", size=15, symbol="star",
                                         line=dict(color="white", width=1)),
                             text=[f"  {grade_name} @ {T_aust:.0f} C"],
                             textposition="middle right",
                             textfont=dict(color="#f8fafc", size=12),
                             name="Austenitizing point",
                             hovertemplate=(f"C = {carbon:.2f} wt%<br>"
                                            f"T = {T_aust:.0f} C<br>"
                                            f"Ae3 + 20 = {Ae3 + 20:.0f} C<extra></extra>")))

    fig.add_trace(go.Scatter(x=[carbon, carbon], y=[T_aust, 310.0], mode="lines",
                             line=dict(color="#f87171", width=2.5, dash="dash"),
                             name="Quench path (fast cool)",
                             hoverinfo="skip"))
    fig.add_annotation(x=carbon, y=310.0, ax=carbon, ay=Ms,
                       xref="x", yref="y", axref="x", ayref="y",
                       showarrow=True, arrowhead=3, arrowsize=1.3,
                       arrowwidth=2, arrowcolor="#f87171", text="")
    status = ("fully austenitized" if above
              else "below Ae3 + 20 C: incomplete austenitization")
    fig.add_annotation(x=0.02, y=1170.0, xref="paper", yref="y", showarrow=False,
                       xanchor="left", text=f"Point is {status}",
                       font=dict(size=12, color="#34d399" if above else "#f87171"))

    fig.update_layout(
        title=f"Fe-Fe3C Phase Diagram — {grade_name} at {carbon:.2f} wt% C",
        xaxis_title="Carbon (wt%)",
        yaxis_title="Temperature (°C)",
        xaxis=dict(range=(0.0, 2.2)),
        yaxis=dict(range=(300.0, 1200.0)),
        template="plotly_dark",
        height=520,
        legend=dict(orientation="h", yanchor="top", y=-0.18, x=0),
        margin=dict(t=60, b=95),
    )
    return fig
