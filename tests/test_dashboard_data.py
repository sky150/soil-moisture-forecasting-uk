from datetime import date

import pandas as pd
import pytest

from common.storage import Storage
from common.store import FeatureStore
from dashboard.data import NoData, bucket_data


@pytest.fixture
def fs(tmp_path):
    return FeatureStore(Storage(str(tmp_path / "store")), "BALRD", "v1")


def _record(target: str, status: str = "ok", version: str = "2") -> pd.DataFrame:
    ok = status == "ok"
    return pd.DataFrame({"issue_date": ["x"], "status": [status], "reason": ["" if ok else "why"],
                         "prediction": [40.0 if ok else float("nan")], "persistence": [39.0 if ok else float("nan")],
                         "mode": ["live"], "model_name": ["m" if ok else ""], "model_version": [version if ok else ""],
                         "model_variant": ["lgbm_with_fc" if ok else ""], "model_git_sha": ["abc1234" if ok else ""],
                         "model_run_url": ["u" if ok else ""]},
                        index=pd.Index([pd.Timestamp(target)], name="target_date"))


def test_bucket_data_takes_the_model_from_the_newest_successful_forecast(fs):
    fs.write_observations(pd.DataFrame({"cosmos_vwc": [40.0]}, index=pd.DatetimeIndex(["2026-12-28"], name="date")))
    fs.write_prediction(date(2026, 12, 29), _record("2026-12-29", version="1"))
    fs.write_prediction(date(2026, 12, 30), _record("2026-12-30", version="2"))
    fs.write_prediction(date(2026, 12, 31), _record("2026-12-31", status="no_frozen_row"))
    d = bucket_data(fs)
    assert not d.mock and d.champion.version == "2" and d.champion.variant == "lgbm_with_fc"
    assert list(d.predictions.index.strftime("%m-%d")) == ["12-29", "12-30", "12-31"]


def test_bucket_data_without_records_says_so(fs):
    with pytest.raises(NoData):
        bucket_data(fs)
