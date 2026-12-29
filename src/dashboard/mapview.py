"""Map tab: a drawn top view of the field the probe measures, coloured by wetness.

A cosmic-ray probe measures the average water content of roughly a 200 m circle around it.
The circle is coloured by the anomaly: VWC minus the median of the same time of year (+-15 days).
Around it: a small UK locator, a row with the last days and tomorrow, and Play/slider over 90 days.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from plotly.colors import sample_colorscale

from dashboard.data import DashboardData
from dashboard.seasonality import anomaly, seasonal_median

LAT, LON = 56.482297, -3.1114881       # BALRD
# Diverging dry (brown) <-> wet (blue), grey midpoint; arms validated with the dataviz palette check.
SCALE = [[0.0, "#8c510a"], [0.25, "#c7924a"], [0.5, "#efefef"], [0.75, "#519ced"], [1.0, "#1b64be"]]
LIMIT = 4.0                            # pp; colour saturates beyond +-4 pp
HISTORY_DAYS = 90
ROW_DAYS = 6                           # measured days in the row, plus tomorrow

FIELDS = [  # stylised parcels around the probe, viewBox 0 0 640 440
    ("M0,0 L250,0 L190,170 L0,120 Z", "#e7e2d3"), ("M250,0 L640,0 L640,150 L400,185 L190,170 Z", "#dfe6d2"),
    ("M0,120 L190,170 L150,300 L0,280 Z", "#d9e2cc"), ("M190,170 L400,185 L380,330 L150,300 Z", "#e9e4d6"),
    ("M400,185 L640,150 L640,330 L380,330 Z", "#e3dccb"), ("M0,280 L150,300 L120,440 L0,440 Z", "#e6e0d0"),
    ("M150,300 L380,330 L360,440 L120,440 Z", "#dce4cf"), ("M380,330 L640,330 L640,440 L360,440 Z", "#e8e3d4"),
]


def colour(a: float) -> str:
    t = float(np.clip((a + LIMIT) / (2 * LIMIT), 0, 1))
    return sample_colorscale(SCALE, [t])[0]


@dataclass(frozen=True)
class Day:
    date: pd.Timestamp
    value: float
    anom: float
    forecast: bool

    def payload(self) -> dict:
        side = "wetter" if self.anom >= 0 else "drier"
        return dict(title=f"{'Forecast' if self.forecast else 'Measured'} {self.date:%a %d %b}",
                    short=f"{self.date:%a %d}" + (" forecast" if self.forecast else ""),
                    value=f"{self.value:.1f}", words=f"{abs(self.anom):.1f} pp {side} than usual",
                    colour=colour(self.anom), fc=self.forecast)


def days(data: DashboardData, n: int = HISTORY_DAYS) -> list[Day]:
    """The last n measured days and tomorrow's forecast, each with its anomaly."""
    vwc = data.observations["cosmos_vwc"].dropna()
    anom = anomaly(vwc)
    out = [Day(d, float(vwc[d]), float(anom[d]), False) for d in vwc.index[-n:]]
    ok = data.predictions[data.predictions["status"] == "ok"]
    nxt = ok.iloc[-1]
    out.append(Day(nxt.name, float(nxt["prediction"]),
                   float(nxt["prediction"] - seasonal_median(vwc, nxt.name)), True))
    return out


def locator() -> go.Figure:
    fig = go.Figure(go.Scattergeo(lon=[LON], lat=[LAT], mode="markers", hoverinfo="skip",
                                  marker=dict(size=10, color="#191919", line=dict(width=2, color="white"))))
    fig.update_geos(projection_type="mercator", resolution=50, lonaxis_range=[-8.5, 2.0],
                    lataxis_range=[49.9, 59.0], showland=True, landcolor="#ebe6da", showocean=True,
                    oceancolor="#eef3f7", showcoastlines=True, coastlinecolor="#b5b5b5", coastlinewidth=0.6,
                    showcountries=True, countrycolor="#d0d0d0", showframe=False)
    fig.update_layout(height=260, margin=dict(l=0, r=0, t=0, b=0), showlegend=False)
    return fig


def field_html(ds: list[Day]) -> str:
    payload = [d.payload() for d in ds]
    first_chip = len(ds) - (ROW_DAYS + 1)
    parcels = "".join(f'<path d="{p}" fill="{c}" stroke="#ffffff" stroke-width="3"/>' for p, c in FIELDS)
    stops = "".join(f'<stop offset="{o * 100:.0f}%" stop-color="{c}"/>' for o, c in SCALE)
    return f"""
<style>
  body {{ margin:0 auto; max-width:720px; font-family:'Source Sans Pro',sans-serif; color:#191919; }}
  #title {{ font-weight:600; font-size:15px; margin:2px 0 8px; }}
  .row {{ display:flex; justify-content:space-between; margin-top:10px; }}
  .chip {{ flex:1; text-align:center; cursor:pointer; padding:4px 0 6px; border-bottom:2px solid transparent; }}
  .chip.on {{ border-bottom-color:#191919; }}
  .dot {{ width:22px; height:22px; border-radius:50%; margin:0 auto 4px; border:2px solid #fff;
          box-shadow:0 0 0 1px #d0d0d0; }}
  .chip .v {{ font-size:13px; font-weight:600; }}
  .chip .d {{ font-size:12px; color:#666; }}
  .ctl {{ display:flex; gap:10px; align-items:center; margin-top:8px; }}
  button {{ border:1px solid #ccc; background:#fff; border-radius:6px; padding:3px 12px; cursor:pointer; }}
  input[type=range] {{ flex:1; accent-color:#191919; }}
</style>
<div id="title"></div>
<svg viewBox="0 0 640 440" style="width:100%;border-radius:6px;display:block">
  {parcels}
  <path d="M0,395 C200,370 420,410 640,380" stroke="#ffffff" stroke-width="9" fill="none"/>
  <circle id="ring" cx="300" cy="230" r="150" fill="#efefef" fill-opacity="0.85" stroke="#ffffff" stroke-width="3"/>
  <rect x="293" y="223" width="14" height="14" rx="2" fill="#191919"/>
  <g transform="translate(330,206)">
    <rect width="132" height="48" rx="6" fill="#ffffff" fill-opacity="0.95"/>
    <text id="val" x="12" y="33" font-size="26" font-weight="700"></text>
  </g>
  <g transform="translate(24,412)">
    <line x1="0" y1="0" x2="150" y2="0" stroke="#191919" stroke-width="2"/>
    <line x1="0" y1="-5" x2="0" y2="5" stroke="#191919" stroke-width="2"/>
    <line x1="150" y1="-5" x2="150" y2="5" stroke="#191919" stroke-width="2"/>
    <text x="75" y="-8" font-size="12" text-anchor="middle">about 200 m</text>
  </g>
  <text x="300" y="398" font-size="12" text-anchor="middle" fill="#444">area the probe measures</text>
  <defs><linearGradient id="g">{stops}</linearGradient></defs>
  <g transform="translate(456,412)">
    <rect width="160" height="10" rx="2" fill="url(#g)"/>
    <text x="0" y="-5" font-size="11">drier</text><text x="80" y="-5" font-size="11" text-anchor="middle">usual</text>
    <text x="160" y="-5" font-size="11" text-anchor="end">wetter</text>
  </g>
</svg>
<div class="row" id="chips"></div>
<div class="ctl">
  <button id="play">Play {HISTORY_DAYS} days</button>
  <input id="slider" type="range" min="0" max="{len(ds) - 1}" value="{len(ds) - 1}">
</div>
<script>
const D = {json.dumps(payload)}, FIRST = {first_chip};
const s = document.getElementById('slider'), ring = document.getElementById('ring');
const chips = document.getElementById('chips');
D.slice(FIRST).forEach((d, k) => {{
  const c = document.createElement('div');
  c.className = 'chip'; c.dataset.i = FIRST + k;
  c.innerHTML = `<div class="dot" style="background:${{d.colour}};${{d.fc ? 'box-shadow:0 0 0 2px #191919' : ''}}"></div>`
              + `<div class="v">${{d.value}} %</div><div class="d">${{d.short}}</div>`;
  c.onclick = () => {{ stop(); s.value = c.dataset.i; show(+s.value); }};
  chips.appendChild(c);
}});
function show(i) {{
  const d = D[i];
  ring.setAttribute('fill', d.colour);
  ring.setAttribute('stroke-dasharray', d.fc ? '10 6' : 'none');
  document.getElementById('val').textContent = d.value + ' %';
  document.getElementById('title').textContent = d.title + ': ' + d.words;
  chips.querySelectorAll('.chip').forEach(c => c.classList.toggle('on', +c.dataset.i === i));
}}
s.oninput = () => {{ stop(); show(+s.value); }};
let t = null;
function stop() {{ if (t) {{ clearInterval(t); t = null; }} }}
document.getElementById('play').onclick = () => {{
  if (t) {{ stop(); return; }}
  s.value = 0; show(0);
  t = setInterval(() => {{ if (+s.value >= D.length - 1) {{ stop(); return; }}
                          s.value = +s.value + 1; show(+s.value); }}, 150);
}};
show(D.length - 1);
</script>"""


def map_view(data: DashboardData) -> None:
    ds = days(data)
    left, right = st.columns([2.4, 1], gap="large")
    with left:
        components.html(field_html(ds), height=650)
    with right:
        st.plotly_chart(locator(), width="stretch", config={"displayModeBar": False, "staticPlot": True})
        st.caption("Balruddery, near Dundee. The circle shows the field around the probe; the dashed outline "
                   "is the forecast.")
