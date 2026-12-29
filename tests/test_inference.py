"""Inference pipeline: one forecast per target day from the frozen row (MS4).

Most tests use a small LightGBM model wrapped as a Champion; one test loads it from a
local MLflow registry, as the daily job does from DagsHub.
"""
from datetime import date
import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

from common.features import FEATURE_COLUMNS
from common.storage import Storage
from common.store import FeatureStore
from inference import pipeline
from training.tracking import Champion, Tracker

TODAY = date(2026, 12, 29)
TARGET = date(2026, 12, 30)
FEATURES = ["vwc_latest", "precip_sum3", "precip_fc_gap_sum"]


def booster() -> lgb.Booster:
    """Tomorrow = latest value + rain; enough for the model to give distinct predictions."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.uniform(0, 40, size=(300, 3)), columns=FEATURES)
    y = X["vwc_latest"] + 0.2 * X["precip_sum3"]
    return lgb.train({"objective": "regression", "verbose": -1, "num_threads": 1, "seed": 1},
                     lgb.Dataset(X, label=y), num_boost_round=20)


def champion(model: lgb.Booster | None = None) -> Champion:
    return Champion("2", "lgbm_with_fc", date(2025, 10, 26), model or booster(),
                    {"git_sha": "b0486f0", "github_run_url": "https://github.com/o/r/actions/runs/1"})


def frozen_row(target: date, vwc: float = 36.8) -> pd.DataFrame:
    row = pd.DataFrame({c: [1.0] for c in FEATURE_COLUMNS}, index=pd.DatetimeIndex([target], name="target_date"))
    row["vwc_latest"] = vwc
    row["issue_date"] = pd.Timestamp(target) - pd.Timedelta(days=1)
    return row


def snapshot(issue: date, target: date, inference_ok: bool = True, forecast: float | None = 3.0) -> pd.DataFrame:
    f = pd.DataFrame({c: [1.0] for c in FEATURE_COLUMNS}, index=pd.DatetimeIndex([target], name="date"))
    f["inference_ok"] = inference_ok
    f["precip_fc_gap_sum"] = forecast
    return f


@pytest.fixture
def fs(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_SHA", "c0ffee1")
    return FeatureStore(Storage(str(tmp_path / "store")), "BALRD", "v1")


def cache(model=None, calls=None):
    def load():
        if calls is not None:
            calls.append(1)
        return champion(model)
    return pipeline.ChampionCache(load)


def test_forecasts_tomorrow_from_the_row_frozen_today(fs):
    fs.write_issued(TARGET, frozen_row(TARGET, vwc=36.8))
    record = pipeline.predict_today(fs, cache(), "soil-moisture-balrd", TODAY)

    stored = fs.read_prediction(TARGET)
    assert stored.equals(record)
    r = stored.iloc[0]
    assert stored.index[0] == pd.Timestamp(TARGET)
    assert (r["status"], r["mode"], r["issue_date"]) == ("ok", "live", "2026-12-29")
    assert r["persistence"] == 36.8 and 20 < r["prediction"] < 50
    assert (r["model_name"], r["model_version"], r["model_variant"]) == ("soil-moisture-balrd", "2", "lgbm_with_fc")
    assert (r["model_git_sha"], r["code_git_sha"]) == ("b0486f0", "c0ffee1")


def test_an_issued_forecast_is_never_overwritten(fs):
    fs.write_issued(TARGET, frozen_row(TARGET))
    first = pipeline.predict_today(fs, cache(), "m", TODAY)
    fs.write_issued(TARGET, frozen_row(TARGET, vwc=10.0))  # even if the row changed
    assert pipeline.predict_today(fs, cache(), "m", TODAY) is None
    assert fs.read_prediction(TARGET)["prediction"].iloc[0] == first["prediction"].iloc[0]


@pytest.mark.parametrize("snap, reason", [
    (None, "daily pipeline did not run"),
    (dict(inference_ok=False), "observation of 2026-12-28 not published"),
    (dict(forecast=None), "forecast snapshot of 2026-12-29 missing"),
])
def test_no_frozen_row_means_no_forecast_and_a_reason(fs, snap, reason):
    if snap is not None:
        fs.write_features(snapshot(TODAY, TARGET, **snap), TODAY, {})
    calls = []
    record = pipeline.predict_today(fs, cache(calls=calls), "m", TODAY)
    r = record.iloc[0]
    assert r["status"] == "no_frozen_row" and reason in r["reason"]
    assert np.isnan(r["prediction"]) and r["model_version"] == ""
    assert calls == []  # no model needed for a day without a row


def test_a_later_run_the_same_day_replaces_the_missing_row_record(fs):
    """10:45: COSMOS not there yet; 13:30: the row is frozen, so the forecast is issued."""
    fs.write_features(snapshot(TODAY, TARGET, inference_ok=False), TODAY, {})
    assert pipeline.predict_today(fs, cache(), "m", TODAY).iloc[0]["status"] == "no_frozen_row"
    fs.write_issued(TARGET, frozen_row(TARGET))
    assert pipeline.predict_today(fs, cache(), "m", TODAY).iloc[0]["status"] == "ok"


def test_no_champion_fails_loudly(fs):
    fs.write_issued(TARGET, frozen_row(TARGET))
    with pytest.raises(pipeline.NoChampion):
        pipeline.predict_today(fs, pipeline.ChampionCache(lambda: None), "m", TODAY)


def test_backfill_marks_records_skips_gaps_and_loads_the_champion_once(fs):
    for d in (date(2026, 12, 20), date(2026, 12, 21), date(2026, 12, 23), TARGET):
        fs.write_issued(d, frozen_row(d))
    calls = []
    written = pipeline.backfill(fs, cache(calls=calls), "m", TODAY)

    p = fs.read_predictions()
    assert written == 10  # targets 20..29: one record per day, forecast or not
    assert list(p.index.date) == [date(2026, 12, d) for d in range(20, 30)]
    assert set(p["mode"]) == {"backfill"}
    assert list(p.loc[p["status"] == "ok"].index.day) == [20, 21, 23]
    assert TARGET not in set(p.index.date)  # today's target is left to the live run
    assert calls == [1]
    assert pipeline.backfill(fs, cache(), "m", TODAY) == 0  # every past day has its record


def test_champion_loads_from_the_registry_with_its_tags(tmp_path, monkeypatch, fs):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    name = "soil-moisture-balrd"
    with mlflow.start_run():
        uri = mlflow.lightgbm.log_model(booster(), name="model").model_uri
    v = mlflow.register_model(uri, name, tags={"variant": "lgbm_with_fc", "git_sha": "b0486f0",
                                                "train_end": "2025-10-26"})
    MlflowClient().set_registered_model_alias(name, "champion", v.version)

    fs.write_issued(TARGET, frozen_row(TARGET))
    record = pipeline.predict_today(fs, pipeline.ChampionCache(Tracker(None, name).champion), name, TODAY)
    r = record.iloc[0]
    assert (r["status"], r["model_version"], r["model_variant"], r["model_git_sha"]) == (
        "ok", "1", "lgbm_with_fc", "b0486f0")
