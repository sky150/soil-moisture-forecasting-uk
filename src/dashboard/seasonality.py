"""Seasonal soil-moisture references for the dashboard. Pure functions, no I/O."""
from __future__ import annotations

import numpy as np
import pandas as pd


def seasonal_median(vwc: pd.Series, when: pd.Timestamp) -> float:
    """Median VWC around the requested day of year (+-15 days) over the whole record."""
    doy = vwc.index.day_of_year.to_numpy()
    d = pd.Timestamp(when).day_of_year
    near = np.abs(((doy - d + 183) % 366) - 183) <= 15
    return float(np.nanmedian(vwc.to_numpy()[near]))


def anomaly(vwc: pd.Series) -> pd.Series:
    """VWC minus the median of the same day of year (+-15 days) over the whole record."""
    doy = vwc.index.day_of_year.to_numpy()
    med = {}
    for d in np.unique(doy):
        near = np.abs(((doy - d + 183) % 366) - 183) <= 15
        med[d] = np.nanmedian(vwc.to_numpy()[near])
    return vwc - pd.Series([med[d] for d in doy], index=vwc.index)
