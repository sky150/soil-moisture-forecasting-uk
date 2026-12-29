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


def test_mock_data_has_tomorrow_and_the_real_gaps():
    d = mock_data()
    assert (d.predictions["status"] == "no_frozen_row").sum() == 11
    assert d.predictions.loc["2026-12-31", "mode"] == "live" and d.mock
