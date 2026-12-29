"""Soil moisture forecast dashboard (MS4).

    uv run --group dashboard streamlit run src/dashboard/app.py

Reads the bucket through the FeatureStore (STORAGE_URI and credentials as for the pipelines).
DASHBOARD_DATA=mock shows synthetic data instead. Admin section: open with ?admin and the
password from env DASHBOARD_ADMIN_PASSWORD.
"""
from __future__ import annotations

import hmac
import os
from datetime import datetime, timedelta, timezone

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import metrics
from common.config import load_config
from common.storage import Storage
from common.store import FeatureStore
from dashboard.data import DashboardData, NoData, bucket_data, mock_data
from dashboard.mapview import map_view

MEASURED, FORECAST, PERSISTENCE = "#191919", "#257de0", "#9c9c9c"
FEATURES = {"precip": "Rainfall (mm)", "ta": "Air temperature (°C)", "rh": "Relative humidity (%)",
            "stp_tsoil20": "Soil temperature 20 cm (°C)"}
ROLLING_WINDOW = 14

st.set_page_config(page_title="Soil moisture forecast", layout="wide")


@st.cache_data(ttl=600)
def load() -> DashboardData:
    if os.environ.get("DASHBOARD_DATA") == "mock":
        return mock_data()
    cfg = load_config()
    return bucket_data(FeatureStore(Storage(cfg.storage_uri), cfg.station.id, cfg.features.version))


def chart(height: int = 320) -> go.Figure:
    fig = go.Figure()
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=10, b=0), hovermode="x unified",
                      legend=dict(orientation="h", y=-0.15), plot_bgcolor="white")
    fig.update_yaxes(gridcolor="#eeeeee")
    return fig


try:
    data = load()
except NoData as e:
    st.title("Soil moisture forecast")
    st.error(f"Nothing to show yet: {e}.")
    st.stop()
pred, obs, champ = data.predictions, data.observations, data.champion
ok = pred[pred["status"] == "ok"]
last_obs = obs["cosmos_vwc"].dropna()

st.title("Soil moisture forecast")
st.write("Soil moisture at Balruddery (COSMOS-UK station BALRD) tomorrow, in % volumetric water content.")
if data.mock:
    st.warning("Demo: this dashboard currently uses synthetic data, not live measurements.")
if ok.empty or last_obs.empty:
    st.error("The dashboard needs at least one successful forecast and one soil-moisture measurement.")
    st.stop()

nxt = ok.iloc[-1]
today = nxt.name - timedelta(days=1)
if not data.mock:
    expected_target = pd.Timestamp(datetime.now(timezone.utc).date() + timedelta(days=1))
    if nxt.name < expected_target:
        st.warning(f"The latest stored forecast targets {nxt.name:%d %b %Y}, not tomorrow. "
                   "It is shown below with its actual target date.")

tab_forecast, tab_monitor = st.tabs(["Forecast", "Monitoring"])

with tab_forecast:
    # ---------------------------------------------------------------- now

    c1, c2, c3, c4 = st.columns(4)
    change = nxt["prediction"] - nxt["persistence"]
    c1.metric(f"Forecast {nxt.name:%d %b}", f"{nxt['prediction']:.1f} %",
              delta=f"{change:+.1f} pp vs persistence", delta_color="off")
    c2.metric(f"Measured {last_obs.index[-1]:%d %b}", f"{last_obs.iloc[-1]:.1f} %")
    c3.metric("Model version", champ.version)
    c4.metric("Persistence", f"{nxt['persistence']:.1f} %")
    lineage = (f"Issue day {(nxt.name - timedelta(days=1)):%d %b %Y} · {nxt['mode'].capitalize()} forecast · "
               f"Model {champ.variant}, commit `{champ.git_sha[:7]}`")
    if champ.run_url:
        lineage += " · [Actions training run](%s)" % champ.run_url
    st.caption(lineage)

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

    # ---------------------------------------------------------------- map
    st.header("In the field")
    map_view(data)

    # ---------------------------------------------------------------- inputs
    with st.expander("Inputs: rainfall, temperature, humidity, soil temperature"):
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



with tab_monitor:
    # ---------------------------------------------------------------- monitoring
    mdays = st.segmented_control("Range", [30, 90, 365], default=90, format_func=lambda d: f"{d} days",
                                 key="monitor_range")
    start = pd.Timestamp(today - timedelta(days=mdays or 90))

    st.subheader("Forecast error")
    st.caption(f"Rolling mean absolute error over the last {ROLLING_WINDOW} scored forecasts. "
               "Lower is better; live and retrospective backfill forecasts are scored separately.")
    scored = metrics.scored(pred, obs)
    s = scored[scored.index >= start]  # the range selected above
    modes = [m for m in ("live", "backfill") if (s["mode"] == m).any()]
    live_ok = ok[ok["mode"] == "live"]
    if (scored["mode"] == "live").any():
        live_note = ""
    elif live_ok.empty:
        live_note = "No live forecast has been issued yet."
    else:
        live_note = (f"No live forecast has been scored yet; the first is for {live_ok.index[0]:%d %b}, "
                     "scored once that day's measurement arrives.")
    if not modes:
        st.info("No forecasts in this range have both a prediction and a measurement yet. "
                "Measurements arrive about two days after a forecast is issued.")
    else:
        mode = st.segmented_control("Forecast type", modes, default=modes[0],
                                    format_func={"live": "Live", "backfill": "Backfill"}.get)
        mode = mode or modes[0]
        sm = s[s["mode"] == mode]
        current = metrics.score(sm)
        if mode == "backfill":
            st.caption(f"Backfill: forecasts made afterwards by the current model v{champ.version}, from the data "
                       "frozen on each issue day. " + live_note)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Forecast MAE", f"{current.mae_model:.2f} pp")
        c2.metric("Persistence MAE", f"{current.mae_persistence:.2f} pp")
        c3.metric("Compared with persistence",
                  f"{abs(current.skill):.0%} {'better' if current.skill >= 0 else 'worse'}",
                  help="Relative difference in MAE. The project target is at least 10 % better.")
        c4.metric("Scored days", current.n)

        e = metrics.rolling_mae(sm, ROLLING_WINDOW)
        if e.empty:
            st.info(f"At least {max(3, ROLLING_WINDOW // 2)} scored {mode} forecasts are needed for this trend.")
        else:
            fig = chart()
            fig.add_trace(go.Scatter(x=e.index, y=e["err_model"], name="Forecast",
                                     line=dict(color=FORECAST, width=2)))
            fig.add_trace(go.Scatter(x=e.index, y=e["err_persistence"], name="Persistence",
                                     line=dict(color=PERSISTENCE, width=2, dash="dot")))
            fig.update_yaxes(title_text="Rolling MAE (pp)", rangemode="tozero")
            st.plotly_chart(fig, width="stretch")


    # ---------------------------------------------------------------- pipeline
    st.subheader("Data and pipeline")
    issued, recorded = metrics.availability(pred, nxt.name, days=30)
    c1, c2, c3, c4 = st.columns(4)
    obs_age = (pd.Timestamp(today) - last_obs.index[-1]).days
    c1.metric("Newest measurement", f"{last_obs.index[-1]:%d %b}",
              help=f"{obs_age} day{'s' if obs_age != 1 else ''} before the issue day of the newest forecast.")
    upd = (data.feature_update or {}).get("updated_at")
    c2.metric("Feature pipeline ran", pd.Timestamp(upd).strftime("%d %b %H:%M UTC") if upd else "unknown")
    written = pred["predicted_at"].dropna().max() if "predicted_at" in pred else None
    c3.metric("Last forecast written", pd.Timestamp(written).strftime("%d %b %H:%M UTC") if written else "unknown")
    c4.metric("Forecasts, last 30 days", f"{issued} of {recorded}")
    st.caption("A day has no forecast when the measurement it needs had not arrived at the issue day.")

    # ---------------------------------------------------------------- details
    st.subheader("Details")
    if modes:
        st.metric(f"Bias, {mode} forecasts", f"{metrics.bias(sm):+.2f} pp",
                  help="Mean of forecast minus measurement over the range selected above. "
                       "Below zero: the model forecasts too dry.")
    st.markdown("**Inputs compared with earlier years**")
    drift = metrics.input_drift(obs, ["cosmos_vwc", *FEATURES], days=30)
    drift.index = [{"cosmos_vwc": "Soil moisture (%)", **FEATURES}[c] for c in drift.index]
    st.dataframe(
        drift.rename(columns={"recent": "Last 30 days", "earlier_median": "Earlier years, median",
                              "earlier_min": "Lowest year", "earlier_max": "Highest year", "years": "Years",
                              "state": "Last 30 days are", "missing": "Missing days"}),
        column_config={c: st.column_config.NumberColumn(format="%.1f") for c in
                       ["Last 30 days", "Earlier years, median", "Lowest year", "Highest year"]},
        width="stretch")
    st.caption(f"Mean of the last 30 days ({obs.index.max() - pd.Timedelta(days=29):%d %b} to {obs.index.max():%d %b}) "
               "against the mean of the same dates in each earlier year. Outside the range of all earlier years "
               "means the model sees conditions it was rarely trained on.")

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
