"""What the dashboard shows, as plain DataFrames, independent of where it comes from.

`bucket_data(fs)` reads what the pipelines wrote (observations and forecast records) through
the FeatureStore. `mock_data()` builds the same structure from synthetic numbers, for working
on the layout without bucket access (env DASHBOARD_DATA=mock).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from common.store import FeatureStore

@dataclass(frozen=True)
class Champion:
    """The model that made the newest forecast, as recorded in that forecast record."""
    model_name: str
    version: str
    variant: str
    git_sha: str
    run_url: str


@dataclass(frozen=True)
class DashboardData:
    predictions: pd.DataFrame   # index target_date: status, reason, prediction, persistence, mode, model_version
    observations: pd.DataFrame  # index date: cosmos_vwc, precip, ta, rh, stp_tsoil20
    champion: Champion
    mock: bool = False
    feature_update: dict | None = None  # features/latest.json: when the feature pipeline last wrote a snapshot


def mock_data(today: date = date(2026, 12, 30)) -> DashboardData:
    """Synthetic but plausible winter data for Balruddery, for the design draft only."""
    rng = np.random.default_rng(7)
    days = pd.date_range(today - timedelta(days=430), today - timedelta(days=1), name="date")
    doy = days.day_of_year.to_numpy()
    season = np.cos(2 * np.pi * (doy - 15) / 365)          # +1 mid-January, -1 mid-July
    rain = rng.gamma(0.6, 4.0, len(days)) * (rng.random(len(days)) < 0.55)
    vwc = np.empty(len(days))
    vwc[0] = 38.0
    for i in range(1, len(days)):
        target = 34 + 8 * season[i]
        vwc[i] = vwc[i - 1] + 0.12 * (target - vwc[i - 1]) + 0.35 * rain[i] - 0.25 + rng.normal(0, 0.4)
    obs = pd.DataFrame({
        "cosmos_vwc": vwc.round(1),
        "precip": rain.round(1),
        "ta": (9 - 6 * season + rng.normal(0, 2.0, len(days))).round(1),
        "rh": np.clip(80 + 8 * season + rng.normal(0, 5, len(days)), 40, 100).round(1),
        "stp_tsoil20": (10 - 6 * season + rng.normal(0, 0.8, len(days))).round(1),
    }, index=days)

    # Forecasts: backfill up to yesterday's target, live from today's; the real gaps of the system.
    targets = pd.date_range(date(2026, 10, 31), today + timedelta(days=1), name="target_date")
    missing = {date(2026, 11, 3): "observation of 2026-11-01 was not available at the last feature run of 2026-11-02",
               date(2026, 11, 10): "no feature snapshot of 2026-11-09, so the reason is not recorded",
               date(2026, 11, 15): "no feature snapshot of 2026-11-14, so the reason is not recorded",
               date(2026, 11, 16): "no feature snapshot of 2026-11-15, so the reason is not recorded",
               date(2026, 11, 17): "no feature snapshot of 2026-11-16, so the reason is not recorded",
               date(2026, 11, 23): "no feature snapshot of 2026-11-22, so the reason is not recorded",
               date(2026, 12, 2): "no feature snapshot of 2026-12-01, so the reason is not recorded",
               date(2026, 12, 3): "observation of 2026-12-01 was not available at the last feature run of 2026-12-02",
               date(2026, 12, 7): "observation of 2026-12-05 was not available at the last feature run of 2026-12-06",
               date(2026, 12, 16): "no feature snapshot of 2026-12-15, so the reason is not recorded",
               date(2026, 12, 28): "observation of 2026-12-26 was not available at the last feature run of 2026-12-27"}
    rows = []
    full = obs["cosmos_vwc"].reindex(obs.index.union(pd.DatetimeIndex([pd.Timestamp(today)])))
    for t in targets:
        mode = "live" if t.date() >= today else "backfill"
        if t.date() in missing:
            rows.append((t, "no_frozen_row", missing[t.date()], np.nan, np.nan, mode, ""))
            continue
        persistence = full.get(t - timedelta(days=2))
        truth = full.get(t)
        base = truth if pd.notna(truth) else persistence
        pred = 0.55 * base + 0.45 * persistence + rng.normal(0, 1.2)
        rows.append((t, "ok", "", round(float(pred), 2), persistence, mode, "2"))
    predictions = pd.DataFrame(rows, columns=["target_date", "status", "reason", "prediction", "persistence", "mode",
                                              "model_version"]).set_index("target_date")

    return DashboardData(
        predictions=predictions,
        observations=obs,
        champion=Champion("soil-moisture-balrd", "2", "lgbm_with_fc", "b0486f0b67aee81c7b23c82446ac0303de9015e5",
                          "https://github.com/sky150/soil-moisture-forecasting-uk/actions/runs/52402236728"),
        mock=True,
        feature_update={"snapshot_date": today.isoformat(), "updated_at": f"{today.isoformat()}T10:47:00+00:00"},
    )


class NoData(Exception):
    """The bucket has no observations or no forecast records yet."""


def bucket_data(fs: FeatureStore) -> DashboardData:
    """Observations and forecast records as the pipelines wrote them; the model from the newest forecast."""
    obs, pred = fs.read_observations(), fs.read_predictions()
    if obs is None or pred is None:
        raise NoData("no observations or no forecast records in the bucket yet")
    obs.index = pd.DatetimeIndex(obs.index)
    pred.index = pd.DatetimeIndex(pred.index, name="target_date")
    pred = pred.sort_index()
    ok = pred[pred["status"] == "ok"]
    if ok.empty:
        raise NoData("no successful forecast in the bucket yet")
    last = ok.iloc[-1]
    champion = Champion(last["model_name"], str(last["model_version"]), last["model_variant"],
                        last["model_git_sha"], last["model_run_url"])
    return DashboardData(predictions=pred, observations=obs, champion=champion, mock=False,
                         feature_update=fs.last_feature_update())
