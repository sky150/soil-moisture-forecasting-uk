"""Training pipeline end to end on a synthetic snapshot, with MLflow in a temporary folder.

Checks the parts that only show up together: the pinned snapshot is recorded with the run
and the model (E1), the policy promotes a model that beats persistence, and a retrain on the
same snapshot keeps the champion (tie rule). Never touches DagsHub: MLFLOW_TRACKING_URI is
set to a local SQLite file before anything reads .env (variables already set win).
"""
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

from common.config import load_config
from common.features import FEATURE_COLUMNS, LABEL
from common.storage import Storage
from common.store import FeatureStore
from training import pipeline

SNAPSHOT = date(2026, 11, 29)


def synthetic_features() -> pd.DataFrame:
    """Rain in the last 3 days raises tomorrow's moisture, so a model can beat persistence."""
    rng = np.random.default_rng(0)
    idx = pd.date_range("2014-06-01", "2026-10-01", name="date")
    f = pd.DataFrame(rng.uniform(0, 10, size=(len(idx), len(FEATURE_COLUMNS))), index=idx, columns=FEATURE_COLUMNS)
    f["vwc_latest"] = rng.uniform(15, 45, len(idx))
    f[LABEL] = f["vwc_latest"] + 0.8 * f["precip_sum3"] - 4
    f.loc[f.index < "2024-02-05", ["precip_fc_issue_day", "precip_fc_target_day", "precip_fc_gap_sum"]] = np.nan
    f["precip_gap_obs"] = rng.uniform(0, 3, len(idx))
    f["is_labelled"] = True
    f["inference_ok"] = True
    return f


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # MLflow puts model artifacts in ./mlruns
    monkeypatch.setenv("STORAGE_URI", str(tmp_path / "store"))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    monkeypatch.setenv("GITHUB_SHA", "abc1234")
    cfg = load_config(Path(__file__).parents[1] / "config" / "settings.yaml")
    fs = FeatureStore(Storage(cfg.storage_uri), cfg.station.id, cfg.features.version)
    fs.write_features(synthetic_features(), SNAPSHOT, {})
    return cfg, fs


def test_train_promotes_records_the_snapshot_and_keeps_the_champion_on_retrain(setup):
    cfg, fs = setup
    first = pipeline.train(cfg, fs, SNAPSHOT)
    assert first.promote and first.candidate in {"lgbm_no_fc", "lgbm_with_fc"}

    client = MlflowClient()
    champion = client.get_model_version_by_alias(cfg.training.model_name, "champion")
    sha = fs.read_features(SNAPSHOT).sha256
    assert champion.tags["snapshot_date"] == "2026-11-29"
    assert champion.tags["snapshot_sha256"] == sha
    assert champion.tags["variant"] == first.candidate

    parent = client.get_run(client.get_model_version(cfg.training.model_name, champion.version).run_id)
    parent = client.get_run(parent.data.tags["mlflow.parentRunId"])
    assert parent.data.params["snapshot_sha256"] == sha
    assert parent.data.params["git_sha"] == "abc1234"
    assert parent.data.tags["decision.promote"] == "True"
    assert "champion_test_mae" in parent.data.metrics  # test window: logged after the decision only

    second = pipeline.train(cfg, fs, SNAPSHOT)
    assert not second.promote
    assert "current champion" in second.reason
    assert client.get_model_version_by_alias(cfg.training.model_name, "champion").version == champion.version
