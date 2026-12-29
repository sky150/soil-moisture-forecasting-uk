"""What the dashboard shows, as plain DataFrames, independent of where it comes from.

`mock_data()` builds a clearly labelled synthetic dataset for the design draft. The
production loader (bucket via FeatureStore) will return the same structure.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

WEATHER = ["precip", "ta", "rh", "stp_tsoil20"]


@dataclass(frozen=True)
class Station:
    id: str
    name: str
    latitude: float
    longitude: float


@dataclass(frozen=True)
class Champion:
    model_name: str
    version: str
    variant: str
    git_sha: str
    run_url: str
    feature_version: str
    val_mae: float
    val_mae_persistence: float
    test_mae: float
    test_mae_persistence: float


@dataclass(frozen=True)
class Runs:
    """Last successful run per pipeline (UTC)."""
    daily: datetime
    train: datetime
    last_observation: date


@dataclass(frozen=True)
class DashboardData:
    station: Station
    predictions: pd.DataFrame   # index target_date: status, reason, prediction, persistence, mode, model_version
    observations: pd.DataFrame  # index date: cosmos_vwc + WEATHER
    climatology: pd.DataFrame   # index day_of_year: p05/p50/p95 per variable (training years)
    champion: Champion
    runs: Runs
    mock: bool = False
    vwc_range: tuple[float, float, float] = field(default=(22.0, 36.0, 48.0))  # dry p10, median, wet p90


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

    # Climatology band from the mock history (production: training years, same day of year +-15 days).
    clim = {}
    for var in ["cosmos_vwc", *WEATHER]:
        s = obs[var]
        rows = []
        for d in range(1, 367):
            near = s[np.abs(((s.index.day_of_year - d + 183) % 366) - 183) <= 15]
            rows.append((d, near.quantile(0.05), near.quantile(0.5), near.quantile(0.95)))
        c = pd.DataFrame(rows, columns=["day_of_year", f"{var}_p05", f"{var}_p50", f"{var}_p95"]).set_index("day_of_year")
        clim[var] = c
    climatology = pd.concat(clim.values(), axis=1)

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
        station=Station("BALRD", "Balruddery", 56.482297, -3.1114881),
        predictions=predictions,
        observations=obs,
        climatology=climatology,
        champion=Champion("soil-moisture-balrd", "2", "lgbm_with_fc", "b0486f0b67aee81c7b23c82446ac0303de9015e5",
                          "https://github.com/sky150/soil-moisture-forecasting-uk/actions/runs/52402236728", "v1",
                          1.9159, 2.2510, 2.2031, 1.9283),
        runs=Runs(daily=datetime(2026, 12, 30, 10, 47, tzinfo=timezone.utc),
                  train=datetime(2026, 12, 28, 23, 43, tzinfo=timezone.utc),
                  last_observation=today - timedelta(days=1)),
        mock=True,
        vwc_range=(float(obs["cosmos_vwc"].quantile(0.1)), float(obs["cosmos_vwc"].median()),
                   float(obs["cosmos_vwc"].quantile(0.9))),
    )
