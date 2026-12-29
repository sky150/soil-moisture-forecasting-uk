"""Monitoring numbers from forecasts and observations. Pure functions, no I/O, no Streamlit.

A forecast for target d is scored once the observation of d exists (about two days after
it was issued). Live and backfill forecasts are always scored separately: a backfill was
made later with a model that may differ from the one of the day.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Score:
    n: int
    mae_model: float
    mae_persistence: float

    @property
    def skill(self) -> float:
        """Relative improvement over persistence: 0.10 = 10 % lower MAE (the proposal's target)."""
        return 1 - self.mae_model / self.mae_persistence if self.n and self.mae_persistence else float("nan")


def scored(predictions: pd.DataFrame, observations: pd.DataFrame) -> pd.DataFrame:
    """Issued forecasts whose target has been observed, with both absolute errors."""
    ok = predictions[predictions["status"] == "ok"]
    j = ok.join(observations["cosmos_vwc"].rename("observed"), how="inner").dropna(subset=["observed"])
    j["err_model"] = (j["prediction"] - j["observed"]).abs()
    j["err_persistence"] = (j["persistence"] - j["observed"]).abs()
    return j


def score(s: pd.DataFrame, mode: str | None = None) -> Score:
    if mode is not None:
        s = s[s["mode"] == mode]
    if s.empty:
        return Score(0, float("nan"), float("nan"))
    return Score(len(s), float(s["err_model"].mean()), float(s["err_persistence"].mean()))


def rolling_mae(s: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    """Rolling MAE over the last `window` scored forecasts (live and backfill together, in time order)."""
    r = s[["err_model", "err_persistence"]].rolling(window, min_periods=max(3, window // 2)).mean()
    return r.dropna()
