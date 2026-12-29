"""Training pipeline end to end on a synthetic snapshot, with MLflow in a temporary folder.

Checks the parts that only show up together: the pinned snapshot is recorded with the run
and the model (E1), the policy promotes a model that beats persistence, a retrain on the
same snapshot keeps the champion (tie rule), a newer snapshot trains on more rows (A1),
the fixed MS3 split never touches the registry, and a registry error fails the run (B2). Never touches DagsHub: MLFLOW_TRACKING_URI is
set to a local SQLite file before anything reads .env (variables already set win).
"""
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import TEMPORARILY_UNAVAILABLE
from mlflow.tracking import MlflowClient

from common.config import load_config
from common.features import FEATURE_COLUMNS, LABEL
from common.storage import Storage
from common.store import FeatureStore
from training import pipeline
from training.split import LeakageError
from training.tracking import Tracker

SNAPSHOT = date(2026, 11, 29)
NEWER = date(2026, 12, 6)


def synthetic_features(last_label: str = "2026-10-01") -> pd.DataFrame:
    """Rain in the last 3 days raises tomorrow's moisture, so a model can beat persistence."""
    rng = np.random.default_rng(0)
    idx = pd.date_range("2014-06-01", last_label, name="date")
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
    monkeypatch.setenv("GITHUB_ACTIONS", "true")  # only a run in Actions may register (B3)
    monkeypatch.setenv("GITHUB_RUN_ID", "42")
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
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
    assert parent.data.params["github_run_url"] == "https://github.com/owner/repo/actions/runs/42"
    assert champion.tags["github_run_url"] == "https://github.com/owner/repo/actions/runs/42"
    assert parent.data.tags["decision.promote"] == "True"
    assert "champion_test_mae" in parent.data.metrics  # test window: logged after the decision only

    second = pipeline.train(cfg, fs, SNAPSHOT)
    assert not second.promote
    assert "current champion" in second.reason
    assert client.get_model_version_by_alias(cfg.training.model_name, "champion").version == champion.version


def parent_run(cfg, name):
    client = MlflowClient()
    exp = client.get_experiment_by_name(cfg.training.experiment)
    (run,) = client.search_runs([exp.experiment_id], f"attributes.run_name = '{name}'")
    return run


def test_a_newer_snapshot_trains_on_more_rows_and_rescores_the_champion(setup):
    """Editorial A1: a week of new labels reaches training; the champion is scored on the new windows."""
    cfg, fs = setup
    fs.write_features(synthetic_features("2026-10-08"), NEWER, {})
    pipeline.train(cfg, fs, SNAPSHOT)
    pipeline.train(cfg, fs, NEWER)

    old = parent_run(cfg, "train-2026-11-29-moving").data
    new = parent_run(cfg, "train-2026-12-06-moving").data
    assert int(new.params["n_train"]) == int(old.params["n_train"]) + 7
    assert (new.params["n_val"], new.params["n_test"]) == (old.params["n_val"], old.params["n_test"]) == ("365", "60")
    assert new.params["test_end"] == "2026-10-08"
    for metric in ("current_champion_val_mae", "current_champion_test_mae", "persistence_test_mae"):
        assert metric in new.metrics


def test_control_variant_is_logged_but_never_promoted(setup):
    cfg, fs = setup
    pipeline.train(cfg, fs, SNAPSHOT)
    client = MlflowClient()
    parent = parent_run(cfg, "train-2026-11-29-moving")
    children = client.search_runs([parent.info.experiment_id], f"tags.mlflow.parentRunId = '{parent.info.run_id}'")
    assert {r.info.run_name for r in children} == {"persistence", "lgbm_no_fc", "lgbm_with_fc", "lgbm_no_fc_since_2024"}
    champion = client.get_model_version_by_alias(cfg.training.model_name, "champion")
    assert champion.tags["variant"] != "lgbm_no_fc_since_2024"
    assert champion.tags["train_end"] == parent.data.params["train_end"]
    assert champion.tags["feature_version"] == "v1"  # inference refuses a champion of another version


def test_fixed_split_reproduces_ms3_without_touching_the_registry(setup):
    cfg, fs = setup
    decision = pipeline.train(cfg, fs, SNAPSHOT, split_mode="fixed")
    assert decision.candidate is not None

    run = parent_run(cfg, "train-2026-11-29-fixed").data
    f = cfg.training.fixed
    assert (run.params["train_end"], run.params["test_start"], run.params["test_end"]) == (
        f.train_end.isoformat(), f.test_start.isoformat(), f.test_end.isoformat())
    assert {"persistence_test_mae", "candidate_test_mae"} <= set(run.metrics)  # E3: test MAE has its reference
    assert "champion_test_mae" not in run.metrics
    with pytest.raises(MlflowException):
        MlflowClient().get_registered_model(cfg.training.model_name)


def test_champion_trained_on_the_validation_window_is_refused(setup):
    """Pinning an older snapshot after a newer one would score the champion on its own training rows."""
    cfg, fs = setup
    fs.write_features(synthetic_features("2026-10-08"), NEWER, {})
    assert pipeline.train(cfg, fs, NEWER).promote
    with pytest.raises(LeakageError, match="trained on targets up to"):
        pipeline.train(cfg, fs, SNAPSHOT)


# ------------------------------------------------------------------ registry errors (editorial B2)
def test_champion_is_none_only_when_the_registry_says_so(setup):
    cfg, fs = setup
    tracker = Tracker(cfg.training.experiment, cfg.training.model_name)
    assert tracker.champion() is None                          # no registered model
    MlflowClient().create_registered_model(cfg.training.model_name)
    assert tracker.champion() is None                          # registered, but no champion alias

    pipeline.train(cfg, fs, SNAPSHOT)
    champ = tracker.champion()
    assert champ is not None and champ.version == "1" and champ.train_end is not None


@pytest.mark.parametrize("method", ["get_registered_model", "get_model_version_by_alias"])
def test_a_registry_error_fails_the_run(setup, monkeypatch, method):
    cfg, fs = setup
    pipeline.train(cfg, fs, SNAPSHOT)

    def unavailable(*args, **kwargs):
        raise MlflowException("503 Service Unavailable", error_code=TEMPORARILY_UNAVAILABLE)

    monkeypatch.setattr(MlflowClient, method, unavailable)
    with pytest.raises(MlflowException, match="503"):
        pipeline.train(cfg, fs, SNAPSHOT)


# ------------------------------------------------------------------ champion only from Actions (editorial B3)
def test_a_local_run_never_changes_the_registry(setup, monkeypatch):
    cfg, fs = setup
    monkeypatch.delenv("GITHUB_ACTIONS")
    decision = pipeline.train(cfg, fs, SNAPSHOT)
    assert decision.promote  # the decision is still made and logged ...
    run = parent_run(cfg, "train-2026-11-29-moving").data
    assert run.tags["decision.promote"] == "True" and "candidate_test_mae" in run.metrics
    with pytest.raises(MlflowException):  # ... but nothing is registered
        MlflowClient().get_registered_model(cfg.training.model_name)


def test_reset_removes_the_alias_logs_why_and_registers_a_new_champion(setup):
    cfg, fs = setup
    pipeline.train(cfg, fs, SNAPSHOT)
    assert not pipeline.train(cfg, fs, SNAPSHOT).promote  # tie: without a reset the champion stays

    assert pipeline.train(cfg, fs, SNAPSHOT, reset_reason="v1 was trained locally").promote
    client = MlflowClient()
    name = cfg.training.model_name
    assert client.get_model_version_by_alias(name, "champion").version in ("2", 2)
    assert "v1 was trained locally" in client.get_registered_model(name).tags["champion_reset"]
    runs = client.search_runs([client.get_experiment_by_name(cfg.training.experiment).experiment_id],
                              "tags.`champion_reset.reason` = 'v1 was trained locally'")
    assert len(runs) == 1 and runs[0].data.tags["champion_reset.previous_version"] == "1"


@pytest.mark.parametrize("local, split", [(True, "moving"), (False, "fixed")])
def test_reset_is_refused_outside_actions_and_on_the_fixed_split(setup, monkeypatch, local, split):
    cfg, fs = setup
    if local:
        monkeypatch.delenv("GITHUB_ACTIONS")
    with pytest.raises(ValueError, match="GitHub Actions"):
        pipeline.train(cfg, fs, SNAPSHOT, split_mode=split, reset_reason="test")
