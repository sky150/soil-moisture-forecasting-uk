import pandas as pd
import pytest

from dashboard.seasonality import anomaly, seasonal_median


def test_seasonal_median_and_anomaly_use_the_target_season():
    first = pd.date_range("2022-12-15", "2023-01-15")
    second = pd.date_range("2023-12-15", "2024-01-15")
    vwc = pd.Series([20.0] * len(first) + [40.0] * len(second), index=first.append(second))

    # The forecast target has its own seasonal reference, independent of the latest row's location.
    assert seasonal_median(vwc, pd.Timestamp("2026-12-31")) == pytest.approx(30.0)
    a = anomaly(vwc)
    assert a.loc["2023-01-01"] == pytest.approx(-10.0)
    assert a.loc["2024-01-01"] == pytest.approx(10.0)
