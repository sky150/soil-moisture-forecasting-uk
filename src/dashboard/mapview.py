"""Map tab: the field the station measures, coloured by how wet it is compared with usual.

A cosmic-ray probe measures the average water content of roughly a 200 m circle around it,
so the map draws that circle on a satellite image and colours it day by day.
Colour = anomaly: measured VWC minus the median of the same time of year (+-15 days).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.colors import sample_colorscale

from dashboard.data import DashboardData

LAT, LON = 56.482297, -3.1114881       # BALRD
RADIUS_M = 200
# Diverging dry (brown) <-> wet (blue), grey midpoint; arms validated with the dataviz palette check.
SCALE = [[0.0, "#8c510a"], [0.25, "#c7924a"], [0.5, "#efefef"], [0.75, "#519ced"], [1.0, "#1b64be"]]
LIMIT = 4.0                            # pp; colour saturates beyond +-4 pp
IMAGERY = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"


def anomaly(vwc: pd.Series) -> pd.Series:
    """VWC minus the median of the same day of year (+-15 days) over the whole record."""
    doy = vwc.index.day_of_year.to_numpy()
    med = {}
    for d in np.unique(doy):
        near = np.abs(((doy - d + 183) % 366) - 183) <= 15
        med[d] = np.nanmedian(vwc.to_numpy()[near])
    return vwc - pd.Series([med[d] for d in doy], index=vwc.index)


def colour(a: float) -> str:
    t = float(np.clip((a + LIMIT) / (2 * LIMIT), 0, 1))
    return sample_colorscale(SCALE, [t])[0]


def circle(n: int = 72) -> tuple[list[float], list[float]]:
    t = np.linspace(0, 2 * np.pi, n)
    dlat = RADIUS_M / 111_320
    dlon = RADIUS_M / (111_320 * np.cos(np.radians(LAT)))
    return list(LAT + dlat * np.sin(t)), list(LON + dlon * np.cos(t))


def headline(when: str, value: float, a: float) -> str:
    side = "wetter" if a >= 0 else "drier"
    return f"{when}: <b>{value:.1f} %</b>, {abs(a):.1f} pp {side} than usual"


def map_view(data: DashboardData, days: int = 90) -> None:
    vwc = data.observations["cosmos_vwc"].dropna()
    anom = anomaly(vwc)
    pred = data.predictions[data.predictions["status"] == "ok"]
    nxt = pred.iloc[-1]
    nxt_anom = float(nxt["prediction"] - (vwc - anom).iloc[-1])  # forecast against today's usual value

    frames_idx = list(vwc.index[-days:])
    lat, lon = circle()

    def traces(value: float, a: float, label: str, forecast: bool = False) -> list:
        return [
            go.Scattermap(lat=lat, lon=lon, mode="lines", fill="toself", fillcolor=colour(a),
                          line=dict(color="white", width=3 if not forecast else 2), opacity=0.75,
                          hoverinfo="skip", showlegend=False),
            go.Scattermap(lat=[LAT], lon=[LON], mode="markers", marker=dict(size=9, color="white"),
                          showlegend=False,
                          hovertemplate=f"{label}<br>{value:.1f} % VWC<br>{a:+.1f} pp vs usual<extra></extra>"),
        ]

    frames = [go.Frame(name=d.strftime("%Y-%m-%d"), data=traces(vwc[d], anom[d], f"Measured {d:%d %b %Y}"),
                       layout=dict(title_text=headline(f"Measured {d:%a %d %b %Y}", vwc[d], anom[d])))
              for d in frames_idx]
    frames.append(go.Frame(name="forecast", data=traces(nxt["prediction"], nxt_anom,
                                                        f"Forecast {nxt.name:%d %b %Y}", forecast=True),
                           layout=dict(title_text=headline(f"Forecast {nxt.name:%a %d %b %Y}", nxt["prediction"],
                                                           nxt_anom))))

    fig = go.Figure(data=frames[-1].data, frames=frames)
    # Colour bar: an invisible trace that only carries the scale.
    fig.add_trace(go.Scattermap(lat=[LAT], lon=[LON], mode="markers", hoverinfo="skip", showlegend=False,
                                marker=dict(size=0.1, color=[0], colorscale=SCALE, cmin=-LIMIT, cmax=LIMIT,
                                            colorbar=dict(title="pp vs usual", tickvals=[-LIMIT, 0, LIMIT],
                                                          ticktext=["drier", "usual", "wetter"], len=0.6,
                                                          thickness=12))))
    steps = [dict(method="animate", label=f.name if f.name != "forecast" else "tomorrow",
                  args=[[f.name], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                       transition=dict(duration=0))]) for f in frames]
    fig.update_layout(
        height=620, margin=dict(l=0, r=0, t=40, b=0), title_text=frames[-1].layout.title.text,
        map=dict(style="white-bg", center=dict(lat=LAT, lon=LON), zoom=15.2,
                 layers=[dict(below="traces", sourcetype="raster", source=[IMAGERY],
                              sourceattribution="Imagery: Esri, Maxar, Earthstar Geographics")]),
        sliders=[dict(active=len(frames) - 1, steps=steps, currentvalue=dict(visible=False),
                      pad=dict(t=10, b=10), len=0.85, x=0.15)],
        updatemenus=[dict(type="buttons", x=0.0, y=0, xanchor="left", yanchor="top", pad=dict(t=10),
                          buttons=[dict(label="Play", method="animate",
                                        args=[None, dict(frame=dict(duration=180, redraw=True), fromcurrent=False,
                                                         transition=dict(duration=0))])])],
    )
    st.plotly_chart(fig, width="stretch", config={"scrollZoom": False})

    strip_x = frames_idx + [nxt.name]
    strip_z = list(anom[frames_idx]) + [nxt_anom]
    strip = go.Figure(go.Heatmap(
        x=strip_x, y=[""], z=[strip_z], colorscale=SCALE, zmin=-LIMIT, zmax=LIMIT, showscale=False, xgap=1,
        customdata=[[f"{v:.1f} %" for v in list(vwc[frames_idx]) + [nxt["prediction"]]]],
        hovertemplate="%{x|%d %b %Y}: %{customdata}, %{z:+.1f} pp<extra></extra>"))
    strip.update_layout(height=100, margin=dict(l=0, r=0, t=0, b=28), plot_bgcolor="white")
    st.plotly_chart(strip, width="stretch", config={"displayModeBar": False})
    st.caption(f"The circle is the area the probe measures (about {RADIUS_M} m). Colour: drier or wetter than "
               f"usual for the time of year. Play runs the last {days} days, then tomorrow's forecast "
               "(the last cell of the strip).")
