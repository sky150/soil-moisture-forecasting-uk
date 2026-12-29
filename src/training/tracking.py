"""MLflow adapter: experiment tracking and the model registry, behind a few named methods.

Where MLflow writes comes from the environment: MLFLOW_TRACKING_URI (+ username and token)
points to DagsHub; without it MLflow uses a local mlflow.db. The pipeline never calls
mlflow directly, so switching to W&B or another registry touches this file only.

Registry convention: one registered model per station; the version the inference
pipeline must load has the alias "champion".
"""
from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import date

import lightgbm as lgb
import mlflow
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST, ErrorCode
from mlflow.tracking import MlflowClient

from training.metrics import Scores
from training.policy import ChampionDecision

CHAMPION = "champion"


@dataclass(frozen=True)
class Champion:
    version: str
    variant: str
    train_end: date | None  # last training target date; None for versions registered before the tag existed
    model: lgb.Booster
    tags: dict[str, str]    # registry tags of the version: git_sha, github_run_url, snapshot_date, ...


class Tracker:
    def __init__(self, experiment: str | None, model_name: str):
        """experiment=None: registry access only (inference), no experiment is created or selected."""
        if experiment is not None:
            mlflow.set_experiment(experiment)
        self.model_name = model_name
        self.client = MlflowClient()

    @contextmanager
    def run(self, name: str, nested: bool = False) -> Generator[None]:
        with mlflow.start_run(run_name=name, nested=nested):
            yield

    def log_params(self, params: dict) -> None:
        mlflow.log_params(params)

    def log_scores(self, prefix: str, scores: Scores) -> None:
        mlflow.log_metrics({f"{prefix}_{k}": float(v) for k, v in asdict(scores).items() if v is not None})

    def log_model(self, model: lgb.Booster, features: list[str]) -> str:
        """Store the model as an artifact of the active run; returns its URI for registering."""
        mlflow.log_dict({"features": features}, "features.json")
        return mlflow.lightgbm.log_model(model, name="model").model_uri

    def log_decision(self, decision: ChampionDecision) -> None:
        mlflow.set_tags({"decision.promote": decision.promote,
                         "decision.candidate": decision.candidate or "",
                         "decision.reason": decision.reason})

    def champion(self) -> Champion | None:
        """The current champion, or None if the registry says there is none yet (editorial B2).

        None only when the registered model does not exist or has no champion alias.
        Every other error (DagsHub down, 5xx, bad token) is raised and fails the run:
        treating it as "no champion" would let a worse model replace a better one.
        The alias is looked up on the registered model, not by catching the error of
        get_model_version_by_alias, because MLflow reports a missing alias with the
        generic INVALID_PARAMETER_VALUE code.
        """
        try:
            registered = self.client.get_registered_model(self.model_name)
        except MlflowException as e:
            if e.error_code == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST):
                return None
            raise
        if CHAMPION not in (registered.aliases or {}):
            return None
        version = self.client.get_model_version_by_alias(self.model_name, CHAMPION)
        model = mlflow.lightgbm.load_model(f"models:/{self.model_name}@{CHAMPION}")
        train_end = version.tags.get("train_end")
        return Champion(str(version.version), version.tags.get("variant", "unknown"),
                        date.fromisoformat(train_end) if train_end else None, model, dict(version.tags))

    def set_tags(self, tags: dict[str, str]) -> None:
        mlflow.set_tags(tags)

    def reset_champion(self, note: str) -> str | None:
        """Remove the champion alias (editorial B3) and record why on the registered model.

        Returns the version that had the alias, or None if there was none. The next
        promotion then only has to beat persistence.
        """
        try:
            registered = self.client.get_registered_model(self.model_name)
        except MlflowException as e:
            if e.error_code == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST):
                return None
            raise
        previous = (registered.aliases or {}).get(CHAMPION)
        if previous is None:
            return None
        self.client.delete_registered_model_alias(self.model_name, CHAMPION)
        self.client.set_registered_model_tag(self.model_name, "champion_reset", note)
        return str(previous)

    def promote(self, model_uri: str, tags: dict[str, str]) -> str:
        """Register the model and move the champion alias to it. Returns the new version."""
        version = mlflow.register_model(model_uri, self.model_name, tags=tags)
        self.client.set_registered_model_alias(self.model_name, CHAMPION, version.version)
        return version.version
