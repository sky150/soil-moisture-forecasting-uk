"""Soil moisture forecast dashboard (MS4).

    uv run --group dashboard streamlit run src/dashboard/app.py

Admin section: open with ?admin and the password from env DASHBOARD_ADMIN_PASSWORD.
Runs on mock data until the bucket loader exists.
"""
from __future__ import annotations

import hmac
import os
from datetime import timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import metrics
from dashboard.mapview import map_view
from dashboard.data import DashboardData, mock_data

MEASURED, FORECAST, PERSISTENCE = "#191919", "#257de0", "#9c9c9c"
FEATURES = {"precip": "Rainfall (mm)", "ta": "Air temperature (°C)", "rh": "Relative humidity (%)",
            "stp_tsoil20": "Soil temperature 20 cm (°C)"}

st.set_page_config(page_title="Soil moisture forecast", layout="centered")


@st.cache_data(ttl=600)
def load() -> DashboardData:
    return mock_data()


def chart(height: int = 320) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=10, b=0), hovermode="x unified",
                      legend=dict(orientation="h", y=-0.15), plot_bgcolor="white")
    fig.update_yaxes(gridcolor="#eeeeee")
    return fig


data = load()
pred, obs, champ = data.predictions, data.observations, data.champion
ok = pred[pred["status"] == "ok"]
nxt = ok.iloc[-1]
last_obs = obs["cosmos_vwc"].dropna()
today = nxt.name - timedelta(days=1)

st.title("Soil moisture forecast")
st.write("Soil moisture at Balruddery (COSMOS-UK station BALRD) tomorrow, in % volumetric water content.")
if data.mock:
    st.caption("Mock data.")

tab_forecast, tab_map = st.tabs(["Forecast", "Map"])

with tab_forecast:
    # ---------------------------------------------------------------- now

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Forecast {nxt.name:%d %b}", f"{nxt['prediction']:.1f} %")
    c2.metric(f"Measured {last_obs.index[-1]:%d %b}", f"{last_obs.iloc[-1]:.1f} %")
    c3.metric("Model version", champ.version)
    c4.metric("Persistence", f"{nxt['persistence']:.1f} %")
    st.caption(f"Model {champ.variant}, trained until {champ.train_end}, commit {champ.git_sha[:7]}.")

    # ---------------------------------------------------------------- history
    st.header("History")
    days = st.segmented_control("Range", [30, 90, 365], default=90, format_func=lambda d: f"{d} days")
    start = pd.Timestamp(today - timedelta(days=days or 90))
    p, o = pred[pred.index >= start], obs[obs.index >= start]
    po = p[p["status"] == "ok"].reindex(pd.date_range(max(start, p.index.min()), p.index.max()))
    fig = chart(380)
    fig.add_trace(go.Scatter(x=o.index, y=o["cosmos_vwc"], name="Measured", line=dict(color=MEASURED, width=2)))
    fig.add_trace(go.Scatter(x=po.index, y=po["prediction"], name="Forecast", line=dict(color=FORECAST, width=2)))
    fig.add_trace(go.Scatter(x=po.index, y=po["persistence"], name="Persistence",
                             line=dict(color=PERSISTENCE, width=2, dash="dot")))
    fig.update_yaxes(title_text="VWC (%)")
    st.plotly_chart(fig, width="stretch")
    st.caption("The measurement arrives two days after the forecast. Gaps: no forecast that day.")

    # ---------------------------------------------------------------- error
    st.header("Error")
    s = metrics.scored(pred, obs)
    e = s.reindex(pd.date_range(s.index.min(), s.index.max()))  # NaN on days without a forecast: the line breaks
    fig = chart()
    fig.add_trace(go.Scatter(x=e.index, y=e["err_model"], name="Forecast", line=dict(color=FORECAST, width=2)))
    fig.add_trace(go.Scatter(x=e.index, y=e["err_persistence"], name="Persistence",
                             line=dict(color=PERSISTENCE, width=2, dash="dot")))
    fig.update_yaxes(title_text="Absolute error (pp)", rangemode="tozero")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Model and baseline")
    st.caption("Mean absolute error in percentage points. Lower is better.")
    live, back = metrics.score(s, "live"), metrics.score(s, "backfill")
    st.dataframe(pd.DataFrame(
        {"Forecast": [champ.test_mae, back.mae_model, live.mae_model],
         "Persistence": [champ.test_mae_persistence, back.mae_persistence, live.mae_persistence],
         "Days": [60, back.n, live.n]},
        index=["Test, last 60 days at training", "Backfill", "Live"]),
        column_config={"Forecast": st.column_config.NumberColumn(format="%.2f"),
                       "Persistence": st.column_config.NumberColumn(format="%.2f")}, width="stretch")

    # ---------------------------------------------------------------- inputs
    st.header("Inputs")
    var = st.segmented_control("Measurement", list(FEATURES), default="precip", format_func=FEATURES.get)
    o = obs[obs.index >= start]
    fig = chart(260)
    if var == "precip":
        fig.add_trace(go.Bar(x=o.index, y=o[var], name=FEATURES[var], marker_color=MEASURED))
    else:
        fig.add_trace(go.Scatter(x=o.index, y=o[var], name=FEATURES[var], line=dict(color=MEASURED, width=2)))
    fig.update_layout(showlegend=False)
    fig.update_yaxes(title_text=FEATURES[var or "precip"])
    st.plotly_chart(fig, width="stretch")



with tab_map:
    map_view(data)

# ---------------------------------------------------------------- admin
def is_admin() -> bool:
    secret = os.environ.get("DASHBOARD_ADMIN_PASSWORD", "")
    if "admin" not in st.query_params or not secret:
        return False
    given = st.text_input("Admin password", type="password")
    return bool(given) and hmac.compare_digest(given, secret)


if is_admin():
    st.header("Days without a forecast")
    gaps = pred[pred["status"] != "ok"][["reason"]]
    gaps.index = gaps.index.strftime("%Y-%m-%d")
    st.dataframe(gaps.rename_axis("Target day").rename(columns={"reason": "Reason"}), width="stretch")
    st.header("Forecasts")
    st.dataframe(pred.sort_index(ascending=False), width="stretch")

st.caption("Data: COSMOS-UK (UKCEH, Open Government Licence), Open-Meteo (CC BY 4.0). "
           "[Code](https://github.com/sky150/soil-moisture-forecasting-uk)")
