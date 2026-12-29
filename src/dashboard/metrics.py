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


def bias(s: pd.DataFrame) -> float:
    """Mean of forecast minus measurement: below zero means the model forecasts too dry."""
    return float((s["prediction"] - s["observed"]).mean()) if not s.empty else float("nan")


def availability(predictions: pd.DataFrame, end: pd.Timestamp, days: int = 30) -> tuple[int, int]:
    """(forecasts issued, target days with a record) over the last `days` target days up to `end`."""
    p = predictions[(predictions.index > end - pd.Timedelta(days=days)) & (predictions.index <= end)]
    return int((p["status"] == "ok").sum()), len(p)


def input_drift(obs: pd.DataFrame, columns: list[str], days: int = 30) -> pd.DataFrame:
    """The last `days` of each input against the same calendar window in earlier years.

    For every earlier year the mean over the same days of the year is computed; the recent mean
    is "usual" when it lies between the lowest and highest of those yearly means.
    Missing = days without a value in the recent window.
    """
    end = obs.index.max()
    start = end - pd.Timedelta(days=days - 1)
    recent = obs.loc[start:end, columns]
    rows = []
    for col in columns:
        yearly = []
        for back in range(1, 30):
            s, e = start - pd.DateOffset(years=back), end - pd.DateOffset(years=back)
            if s < obs.index.min():
                break
            v = obs.loc[s:e, col].dropna()
            if len(v) >= days // 2:
                yearly.append(float(v.mean()))
        now = float(recent[col].mean())
        lo, hi = (min(yearly), max(yearly)) if yearly else (float("nan"), float("nan"))
        state = "no earlier years" if not yearly else ("usual" if lo <= now <= hi else
                                                        ("lower than ever" if now < lo else "higher than ever"))
        rows.append(dict(input=col, recent=now, earlier_median=float(pd.Series(yearly).median()) if yearly
                         else float("nan"), earlier_min=lo, earlier_max=hi, years=len(yearly), state=state,
                         missing=int(recent[col].isna().sum() + days - len(recent))))
    return pd.DataFrame(rows).set_index("input")
