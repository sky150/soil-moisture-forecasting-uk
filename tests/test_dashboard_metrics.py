import math

import pandas as pd
import pytest

from dashboard import metrics
from dashboard.data import mock_data


def _pred():
    idx = pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"])
    return pd.DataFrame({"status": ["ok", "ok", "no_frozen_row", "ok"], "prediction": [40.0, 42.0, float("nan"), 39.0],
                         "persistence": [41.0, 40.0, float("nan"), 39.0], "mode": ["backfill", "live", "live", "live"],
                         "reason": ["", "", "x", ""]}, index=idx)


def test_scored_only_ok_and_observed():
    obs = pd.DataFrame({"cosmos_vwc": [40.5, 43.0, 40.0]}, index=pd.to_datetime(["2026-12-01", "2026-12-02", "2026-12-03"]))
    s = metrics.scored(_pred(), obs)
    assert list(s.index.strftime("%m-%d")) == ["12-01", "12-02"]  # 03 has no forecast, 04 no observation yet
    assert s["err_model"].tolist() == [0.5, 1.0] and s["err_persistence"].tolist() == [0.5, 3.0]


def test_score_by_mode_and_skill():
    obs = pd.DataFrame({"cosmos_vwc": [40.5, 43.0]}, index=pd.to_datetime(["2026-12-01", "2026-12-02"]))
    s = metrics.scored(_pred(), obs)
    live = metrics.score(s, "live")
    assert (live.n, live.mae_model, live.mae_persistence) == (1, 1.0, 3.0)
    assert live.skill == pytest.approx(2 / 3)
    assert metrics.score(s, "backfill").skill == 0.0
    assert math.isnan(metrics.score(s.iloc[:0]).skill)


def test_rolling_mae_uses_scored_rows_and_has_a_warm_up():
    idx = pd.date_range("2026-12-01", periods=20)
    s = pd.DataFrame({"err_model": range(20), "err_persistence": [2.0] * 20}, index=idx)
    r = metrics.rolling_mae(s, window=14)
    assert len(r) == 14  # days 7..20: the minimum is seven scored forecasts
    assert r.index[0] == pd.Timestamp("2026-12-07")
    assert r.iloc[0]["err_model"] == pytest.approx(3.0)
    assert r.iloc[-1]["err_model"] == pytest.approx(12.5)
    assert r["err_persistence"].eq(2.0).all()


def test_mock_data_has_tomorrow_and_the_real_gaps():
    d = mock_data()
    assert (d.predictions["status"] == "no_frozen_row").sum() == 11
    assert d.predictions.loc["2026-12-31", "mode"] == "live" and d.mock


def test_bias_sign_means_too_dry():
    s = pd.DataFrame({"prediction": [39.0, 40.0], "observed": [41.0, 42.0]})
    assert metrics.bias(s) == -2.0


def test_availability_counts_issued_over_recorded_days():
    p = _pred()
    assert metrics.availability(p, pd.Timestamp("2026-12-04"), days=30) == (3, 4)
    assert metrics.availability(p, pd.Timestamp("2026-12-04"), days=2) == (1, 2)


def test_input_drift_compares_with_the_same_window_in_earlier_years():
    idx = pd.date_range("2023-01-01", "2026-01-31")
    obs = pd.DataFrame({"ta": 5.0}, index=idx)
    obs.loc["2026-01-02":"2026-01-31", "ta"] = 9.0          # recent window much warmer than every earlier year
    obs.loc["2026-01-10", "ta"] = float("nan")
    d = metrics.input_drift(obs, ["ta"], days=30)
    assert d.loc["ta", "state"] == "higher than ever" and d.loc["ta", "years"] == 3
    assert d.loc["ta", "missing"] == 1
