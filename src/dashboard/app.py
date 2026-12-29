"""Soil moisture forecast dashboard (MS4).

    uv run --group dashboard streamlit run src/dashboard/app.py

Public: tomorrow's forecast, the model in production, forecasts next to the measurements.
Admin (password, env DASHBOARD_ADMIN_PASSWORD): monitoring against persistence and the
days without a forecast. Runs on mock data until the bucket loader exists.
"""
from __future__ import annotations

import hmac
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import metrics
from dashboard.data import DashboardData, mock_data

# ---------------------------------------------------------------- design tokens
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
BRAND, BRAND_DARK = "#1b6b78", "#12343b"
OBSERVED, FORECAST, PERSISTENCE = INK, "#f47230", "#9c9c9c"     # categorical: truth, model, baseline
DRY, MID, WET = "#ec4647", "#efefef", "#257de0"                  # diverging soil-wetness pair, grey midpoint
GOOD, WARNING, CRITICAL = "#0aac23", "#fbb315", "#dc3c3d"        # status, always with icon + label
REPO = "https://github.com/sky150/soil-moisture-forecasting-uk"
MLFLOW = "https://dagshub.com/sky150/soil-moisture-forecasting-uk.mlflow"

st.set_page_config(page_title="Soil moisture forecast · Balruddery", page_icon="🌱", layout="wide")
st.markdown(f"""
<style>
  .block-container {{ padding-top: 3.2rem; max-width: 1320px; }}
  .hero {{ background: {BRAND_DARK}; color: #fff; border-radius: 10px; padding: 22px 28px 18px; margin-bottom: 14px; }}
  .hero .eyebrow {{ text-transform: uppercase; letter-spacing: .08em; font-size: .78rem; opacity: .75; }}
  .hero h1 {{ color: #fff; font-size: 1.9rem; margin: 4px 0 6px; padding: 0; font-weight: 650; }}
  .hero p {{ margin: 0; opacity: .9; max-width: 880px; font-size: .95rem; }}
  .mock {{ background: #fff7e0; border: 1px solid {WARNING}; border-radius: 8px; padding: 8px 14px; margin-bottom: 14px;
           font-size: .9rem; }}
  .kicker {{ color: {MUTED}; font-size: .8rem; text-transform: uppercase; letter-spacing: .06em; margin-bottom: 2px; }}
  .big {{ font-size: 3.1rem; font-weight: 700; line-height: 1.05; color: {INK}; }}
  .big small {{ font-size: 1.2rem; font-weight: 500; color: {MUTED}; }}
  .sub {{ color: {MUTED}; font-size: .9rem; }}
  .chip {{ display: flex; gap: 10px; align-items: flex-start; padding: 9px 0; border-bottom: 1px solid {GRID}; }}
  .chip:last-child {{ border-bottom: 0; }}
  .chip .icon {{ width: 22px; height: 22px; border-radius: 50%; color: #fff; font-weight: 700; font-size: .8rem;
                 display: flex; align-items: center; justify-content: center; flex: none; margin-top: 2px; }}
  .chip .label {{ color: {MUTED}; font-size: .78rem; }}
  .chip .value {{ color: {INK}; font-size: .95rem; font-weight: 600; }}
  .wetness {{ display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .85rem; font-weight: 600;
              border: 1px solid {GRID}; }}
  .foot {{ color: {MUTED}; font-size: .8rem; border-top: 1px solid {GRID}; margin-top: 28px; padding-top: 12px; }}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- helpers
def style(fig: go.Figure, data: DashboardData, height: int = 360, title: str | None = None) -> go.Figure:
    """Recessive grid and axes, unified hover, and a 'mock data' mark while the draft runs on synthetic data."""
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=36 if title else 10, b=8), paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE, font=dict(color=INK, size=13), hovermode="x unified",
        title=dict(text=title, font=dict(size=14, color=INK), x=0, xanchor="left") if title else None,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, font=dict(size=12)),
        hoverlabel=dict(bgcolor="#fff", bordercolor=GRID, font=dict(color=INK)),
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickcolor=GRID, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=MUTED))
    if data.mock:
        fig.add_annotation(text="MOCK DATA", xref="paper", yref="paper", x=1, y=0.02, showarrow=False,
                           font=dict(size=11, color="#b07a00"), xanchor="right", yanchor="bottom")
    return fig


def wetness_colour(value: float, dry: float, mid: float, wet: float) -> str:
    """Diverging dry (red) -> usual (grey) -> wet (blue), interpolated in RGB."""
    def mix(a: str, b: str, t: float) -> str:
        ca, cb = [int(a[i:i + 2], 16) for i in (1, 3, 5)], [int(b[i:i + 2], 16) for i in (1, 3, 5)]
        return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(ca, cb))
    if value <= mid:
        return mix(DRY, MID, float(np.clip((value - dry) / (mid - dry), 0, 1)))
    return mix(MID, WET, float(np.clip((value - mid) / (wet - mid), 0, 1)))


def wetness_label(value: float, doy: int, data: DashboardData) -> tuple[str, str]:
    """How the value compares with the usual range for this time of year."""
    c = data.climatology.loc[doy]
    lo, med, hi = c["cosmos_vwc_p05"], c["cosmos_vwc_p50"], c["cosmos_vwc_p95"]
    if value < lo:
        return "Much drier than usual", DRY
    if value > hi:
        return "Much wetter than usual", WET
    if value < med - 1:
        return "Drier than usual", DRY
    if value > med + 1:
        return "Wetter than usual", WET
    return "Usual for the season", MUTED


def chip(state: str, label: str, value: str) -> str:
    colour, icon = {"good": (GOOD, "✓"), "warning": (WARNING, "!"), "critical": (CRITICAL, "✕"),
                    "info": (BRAND, "i")}[state]
    return (f'<div class="chip"><div class="icon" style="background:{colour}">{icon}</div>'
            f'<div><div class="label">{label}</div><div class="value">{value}</div></div></div>')


def fmt_day(d) -> str:
    return pd.Timestamp(d).strftime("%a %-d %b")


# ---------------------------------------------------------------- data
@st.cache_data(ttl=600)
def load() -> DashboardData:
    return mock_data()


data = load()
now = datetime(2026, 12, 30, 15, 0, tzinfo=timezone.utc) if data.mock else datetime.now(timezone.utc)
today = now.date()
pred, obs = data.predictions, data.observations
ok = pred[pred["status"] == "ok"]
nxt = ok[ok.index >= pd.Timestamp(today)].iloc[-1:]
next_day, next_val = nxt.index[0], float(nxt["prediction"].iloc[0])
last_obs_day = obs["cosmos_vwc"].dropna().index.max()
last_obs_val = float(obs.loc[last_obs_day, "cosmos_vwc"])
dry, mid, wet = data.vwc_range

# ---------------------------------------------------------------- header
st.markdown(f"""
<div class="hero">
  <div class="eyebrow">COSMOS-UK station {data.station.id} · {data.station.name}, Scotland · daily forecast</div>
  <h1>How wet will the soil be tomorrow?</h1>
  <p>Every morning a LightGBM model forecasts tomorrow's average field-scale soil moisture (volumetric water
  content, %) from the soil and weather measured up to yesterday and today's rain forecast. Forecasts are shown
  next to the measurements that arrive two days later, and compared with persistence ("tomorrow = latest value").</p>
</div>
""", unsafe_allow_html=True)
if data.mock:
    st.markdown('<div class="mock"><b>Design draft.</b> Every number on this page is synthetic (mock data). '
                'The layout is final; the data source is not connected yet.</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- overview
c1, c2 = st.columns([1.2, 1], gap="medium")

with c1, st.container(border=True):
    label, colour = wetness_label(next_val, next_day.day_of_year, data)
    delta = next_val - last_obs_val
    st.markdown(f"""
      <div class="kicker">Forecast for {fmt_day(next_day)}</div>
      <div class="big">{next_val:.1f}<small> % VWC</small></div>
      <div class="sub">{'+' if delta >= 0 else '−'}{abs(delta):.1f} points vs. latest measurement
      ({last_obs_val:.1f} % on {fmt_day(last_obs_day)})</div>
      <div style="margin-top:8px"><span class="wetness" style="color:{colour if colour != MUTED else INK};
      border-color:{colour}">{label}</span></div>
    """, unsafe_allow_html=True)
    steps = np.linspace(15, 55, 41)
    gauge = go.Figure(go.Indicator(
        mode="gauge", value=next_val,
        gauge=dict(
            shape="bullet", axis=dict(range=[15, 55], ticksuffix="%", tickfont=dict(size=11, color=MUTED)),
            bar=dict(color=INK, thickness=0.28),
            steps=[dict(range=[a, b], color=wetness_colour((a + b) / 2, dry, mid, wet))
                   for a, b in zip(steps[:-1], steps[1:])],
            threshold=dict(line=dict(color=INK, width=2), thickness=0.9, value=last_obs_val),
        ),
    ))
    gauge.update_layout(height=74, margin=dict(l=10, r=14, t=8, b=22), paper_bgcolor=SURFACE)
    st.plotly_chart(gauge, width="stretch", config={"displayModeBar": False})
    st.caption("Bar: forecast · line: latest measurement · red = dry, grey = usual, blue = wet for BALRD.")

with c2, st.container(border=True):
    c = data.champion
    st.markdown('<div class="kicker">Model in production</div>', unsafe_allow_html=True)
    st.markdown(
        chip("info", "Registry", f"{c.model_name}@champion · version {c.version}")
        + chip("info", "Variant", c.variant)
        + chip("info", "Trained from commit", f'<a href="{REPO}/commit/{c.git_sha}">{c.git_sha[:7]}</a> · '
                                              f'<a href="{c.run_url}">training run</a>'),
        unsafe_allow_html=True)

# ---------------------------------------------------------------- forecast vs measurement
st.markdown("#### Forecast vs. measurement")
days = st.segmented_control("Period", [30, 60, 90], default=60, format_func=lambda d: f"{d} days",
                            key="fc_period", label_visibility="collapsed")
start = pd.Timestamp(today - timedelta(days=days or 60))
p = pred[pred.index >= start]
o = obs[obs.index >= start]
f = go.Figure()
back = p[p["mode"] == "backfill"]
if not back.empty:
    f.add_vrect(x0=back.index.min() - pd.Timedelta(hours=12), x1=back.index.max() + pd.Timedelta(hours=12),
                fillcolor="#f3f5f4", line_width=0, layer="below")
    f.add_annotation(x=back.index.min(), y=1, yref="paper", xanchor="left", yanchor="top", showarrow=False,
                     text="Backfill: forecast afterwards, not on the day", font=dict(size=11, color=MUTED))
f.add_trace(go.Scatter(x=o.index, y=o["cosmos_vwc"], name="Measured", mode="lines",
                       line=dict(color=OBSERVED, width=2), hovertemplate="%{y:.1f} %"))
po = p[p["status"] == "ok"]
f.add_trace(go.Scatter(x=po.index, y=po["persistence"], name="Persistence (baseline)", mode="lines",
                       line=dict(color=PERSISTENCE, width=2, dash="dot"), hovertemplate="%{y:.1f} %"))
for mode, symbol, name in (("backfill", "circle-open", "Forecast (backfill)"), ("live", "circle", "Forecast (live)")):
    pm = po[po["mode"] == mode]
    if not pm.empty:  # one row per day, NaN where there is no forecast, so the line breaks there
        pm = pm.reindex(pd.date_range(pm.index.min(), pm.index.max()))
    f.add_trace(go.Scatter(x=pm.index, y=pm["prediction"], name=name, mode="lines+markers",
                           line=dict(color=FORECAST, width=2), connectgaps=False,
                           marker=dict(symbol=symbol, size=8, color=FORECAST, line=dict(width=2, color=FORECAST)),
                           hovertemplate="%{y:.1f} %"))
gaps = p[p["status"] != "ok"]
if not gaps.empty:
    y0 = float(np.nanmin([o["cosmos_vwc"].min(), po["prediction"].min()])) - 1.2
    f.add_trace(go.Scatter(x=gaps.index, y=[y0] * len(gaps), name="No forecast", mode="markers",
                           marker=dict(symbol="x-thin", size=10, line=dict(width=2, color=MUTED)),
                           customdata=gaps["reason"], hovertemplate="no forecast: %{customdata}"))
f.add_annotation(x=next_day, y=next_val, text=f"<b>{next_val:.1f} %</b>", showarrow=True, arrowhead=0, ax=28,
                 ay=-26, font=dict(color=INK, size=13), arrowcolor=MUTED)
f.update_yaxes(title_text="Soil moisture (VWC, %)", title_font=dict(size=12, color=MUTED))
st.plotly_chart(style(f, data, height=420), width="stretch")
st.caption("A forecast is issued on day D with data up to D−1 for D+1. The measurement for D+1 arrives about "
           "two days later. Without a measurement of D−1 there is no forecast (marked ✕, hover for the reason).")
# ---------------------------------------------------------------- admin
def is_admin() -> bool:
    """Admin view only with ?admin in the URL and the password from DASHBOARD_ADMIN_PASSWORD."""
    secret = os.environ.get("DASHBOARD_ADMIN_PASSWORD", "")
    if "admin" not in st.query_params or not secret:
        return False
    given = st.text_input("Admin password", type="password")
    return bool(given) and hmac.compare_digest(given, secret)


if is_admin():
    st.divider()
    st.markdown("### Admin: monitoring")
    t_perf, t_sys = st.tabs(["Model performance", "Forecast availability"])
    with t_perf:
        s = metrics.scored(pred, obs)
        live, back = metrics.score(s, "live"), metrics.score(s, "backfill")
        cols = st.columns(4)
        for col, (title, sc) in zip(cols[:2], (("Live forecasts", live), ("Backfill forecasts", back))):
            with col, st.container(border=True):
                st.markdown(f'<div class="kicker">{title} · {sc.n} scored day{"s" if sc.n != 1 else ""}</div>',
                            unsafe_allow_html=True)
                if sc.n:
                    st.metric("MAE model", f"{sc.mae_model:.2f} pp",
                              delta=f"{sc.mae_model - sc.mae_persistence:+.2f} vs persistence", delta_color="inverse")
                else:
                    st.metric("MAE model", "–", help="Scored once the measurement of the target day arrives.")
        with cols[2], st.container(border=True):
            sk = back.skill if live.n < 7 else live.skill
            state = "good" if sk >= 0.10 else "warning" if sk > 0 else "critical"
            st.markdown('<div class="kicker">Skill vs. persistence</div>', unsafe_allow_html=True)
            st.metric("Lower MAE than persistence", f"{sk:+.0%}", help="Target from the proposal: at least 10 % lower.")
            st.markdown(chip(state, "Target ≥ 10 %", "met" if state == "good" else "not met"), unsafe_allow_html=True)
        with cols[3], st.container(border=True):
            st.markdown('<div class="kicker">At training (run B)</div>', unsafe_allow_html=True)
            c = data.champion
            st.markdown(f"Validation MAE **{c.val_mae:.2f}** vs {c.val_mae_persistence:.2f}  \n"
                        f"Test MAE (last 60 days) **{c.test_mae:.2f}** vs {c.test_mae_persistence:.2f}")
            st.caption("pp = percentage points of VWC")
        r = metrics.rolling_mae(s, 14)
        g = go.Figure()
        g.add_trace(go.Scatter(x=r.index, y=r["err_model"], name="Model", line=dict(color=FORECAST, width=2),
                               hovertemplate="%{y:.2f} pp"))
        g.add_trace(go.Scatter(x=r.index, y=r["err_persistence"], name="Persistence", line=dict(color=PERSISTENCE,
                               width=2, dash="dot"), hovertemplate="%{y:.2f} pp"))
        g.update_yaxes(title_text="MAE, last 14 scored days (pp)", title_font=dict(size=12, color=MUTED), rangemode="tozero")
        st.plotly_chart(style(g, data, height=320, title="Rolling error: lower is better"), width="stretch")
        st.caption("Live and backfill forecasts are scored separately in the tiles above. The rolling line uses both, "
                   "in time order; backfill forecasts were made afterwards by the current champion.")

    with t_sys:
        st.markdown("**Forecast availability, last 60 days**")
        start = pd.Timestamp(today - timedelta(days=59))
        days_idx = pd.date_range(start, pd.Timestamp(today) + pd.Timedelta(days=1))
        p = pred.reindex(days_idx)
        state = np.where(p["status"] == "ok", np.where(p["mode"] == "live", 2, 1), np.where(p["status"].isna(), np.nan, 0))
        reason = p["reason"].fillna("").where(p["status"] != "ok", p["mode"].map(
            {"live": "issued on the day", "backfill": "forecast afterwards (backfill)"}))
        strip = go.Figure(go.Heatmap(
            x=days_idx, y=[""], z=[state], customdata=[reason.fillna("not yet issued")], xgap=2,
            colorscale=[[0, WARNING], [0.33, WARNING], [0.34, "#c9ced3"], [0.66, "#c9ced3"], [0.67, GOOD], [1, GOOD]],
            zmin=0, zmax=2, showscale=False, hovertemplate="%{x|%a %-d %b}: %{customdata}<extra></extra>"))
        strip.update_layout(height=104, margin=dict(l=0, r=0, t=4, b=34), paper_bgcolor=SURFACE, plot_bgcolor=SURFACE)
        strip.update_xaxes(showgrid=False, tickfont=dict(color=MUTED, size=11), tickformat="%-d %b")
        st.plotly_chart(strip, width="stretch", config={"displayModeBar": False})
        st.markdown(chip("good", "Issued on the day", f"{int(np.sum(state == 2))} days")
                    + chip("info", "Backfill (forecast afterwards)", f"{int(np.sum(state == 1))} days")
                    + chip("warning", "No forecast: no frozen row", f"{int(np.sum(state == 0))} days"),
                    unsafe_allow_html=True)
        gaps = pred[pred["status"] != "ok"]
        table = gaps[["reason"]].rename(columns={"reason": "Reason"})
        table.index = table.index.strftime("%a %-d %b %Y").rename("Target day")
        st.dataframe(table, width="stretch")

st.markdown(f"""
<div class="foot">
  Data: <a href="https://cosmos.ceh.ac.uk/">COSMOS-UK</a> (UK Centre for Ecology &amp; Hydrology, Open Government
  Licence) and <a href="https://open-meteo.com/">Open-Meteo</a> (CC BY 4.0). Independent student project
  (HSLU, MLOps HS26), not affiliated with UKCEH. Code: <a href="{REPO}">GitHub</a> ·
  Experiments: <a href="{MLFLOW}/#/experiments/0">MLflow on DagsHub</a>.
</div>
""", unsafe_allow_html=True)
