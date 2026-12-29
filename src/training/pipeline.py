"""Training pipeline: pinned snapshot -> train every variant -> score on validation -> maybe promote.

One parent MLflow run per training, one nested run per variant. The parent records the
snapshot (date, path, sha256), the code version and the windows, so the run can be repeated
on the same bytes (editorial E1). The champion is chosen on the validation window only.

Two splits (config `training.split`, or --split):
- moving: the windows follow the snapshot (editorial A1). A new label enters the test window
  first, then validation, then training (after test_days + val_days), so no label stays unused.
  The current champion is re-scored on the same validation and test rows.
- fixed:  the MS3 windows, to reproduce the MS3 result. Evaluation only: the registry is
  neither read nor changed, because a champion trained on newer data may have seen the
  fixed validation window.

The pipeline registers a champion only when GITHUB_ACTIONS is "true" (editorial B3), so every
champion comes from a pushed commit and has a run to point to. This guards against accidental
registration from a laptop; it is not a security boundary (the variable can be set by hand). A local run trains, scores and
logs the decision, but leaves the registry unchanged. Resetting the champion is a
deliberate step with a reason (--reset-champion, or reset_reason in train.yml), logged
on the run and on the registered model.
"""
from __future__ import annotations

import logging
import os
import subprocess
from datetime import date, datetime, timezone
from typing import Literal

import pandas as pd

from common.config import Config, Training
from common.features import LABEL
from common.store import FeatureStore, SnapshotNotFound
from training import models
from training.metrics import Scores, rain_in_gap, score
from training.policy import CandidateResult, ChampionDecision, ChampionPolicy
from training.split import LeakageError, SplitDates, moving_dates, split_by_target_date
from training.tracking import Tracker
from training.variants import PERSISTENCE, VARIANTS

SplitMode = Literal["moving", "fixed"]

log = logging.getLogger(__name__)


def git_sha() -> str:
    """Commit of the code that trains. Actions sets GITHUB_SHA; the Docker image has no .git."""
    if sha := os.environ.get("GITHUB_SHA"):
        return sha
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def in_github_actions() -> bool:
    return os.environ.get("GITHUB_ACTIONS") == "true"


def github_run_url() -> str:
    """Link to the Actions run that trains, or "" outside Actions (editorial E4)."""
    if not (run_id := os.environ.get("GITHUB_RUN_ID")):
        return ""
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    return f"{server}/{os.environ.get('GITHUB_REPOSITORY', '')}/actions/runs/{run_id}"


def last_completed_snapshot(fs: FeatureStore, today: date) -> date:
    """Newest snapshot of a day that is over. Today's can still change (several runs a day)."""
    done = [d for d in fs.list_snapshot_dates() if d < today]
    if not done:
        raise SnapshotNotFound(f"No snapshot before {today}; pass --snapshot YYYY-MM-DD to pin one")
    return done[-1]


def split_dates(t: Training, rows: pd.DataFrame, mode: SplitMode) -> SplitDates:
    if mode == "fixed":
        f = t.fixed
        return SplitDates(t.train_start, f.train_end, f.val_start, f.val_end, f.test_start, f.test_end)
    return moving_dates(rows.index.max().date(), t.train_start, t.val_days, t.test_days)


def train(cfg: Config, fs: FeatureStore, snapshot_date: date | None = None,
          reference_date: date | None = None, split_mode: SplitMode | None = None,
          reset_reason: str | None = None) -> ChampionDecision:
    today = reference_date or datetime.now(timezone.utc).date()
    t = cfg.training
    mode = split_mode or t.split
    can_register = in_github_actions()
    if reset_reason and (mode == "fixed" or not can_register):
        raise ValueError("Resetting the champion needs the moving split inside GitHub Actions (train.yml, "
                         "reset_reason): only a run from a pushed commit may change the registry")
    snap = fs.read_features(snapshot_date or last_completed_snapshot(fs, today))
    if "precip_gap_obs" not in snap.features:
        raise SnapshotNotFound(f"{snap.path} was built before precip_gap_obs existed; run build-features")

    rows = snap.training_rows()
    dates = split_dates(t, rows, mode)
    split = split_by_target_date(rows, dates)
    val, test = split.validation, split.test
    if val.empty or test.empty:
        raise ValueError(f"Empty window: {len(val)} validation, {len(test)} test rows for {dates}")
    rainy_val, rainy_test = rain_in_gap(val["precip_gap_obs"]), rain_in_gap(test["precip_gap_obs"])
    tracker = Tracker(t.experiment, t.model_name)
    log.info("Snapshot %s, %s split: %d train (to %s), %d validation (%s..%s), %d test (%s..%s) rows",
             snap.snapshot_date, mode, len(split.train), dates.train_end, len(val), dates.val_start,
             dates.val_end, len(test), dates.test_start, dates.test_end)

    with tracker.run(f"train-{snap.snapshot_date}-{mode}"):
        tracker.log_params({
            "snapshot_date": snap.snapshot_date.isoformat(), "snapshot_path": snap.path,
            "snapshot_sha256": snap.sha256, "feature_version": fs.version, "station": fs.station,
            "git_sha": git_sha(), "github_run_url": github_run_url(), "split": mode, "experiment": t.experiment, "model_name": t.model_name,
            **{k: v.isoformat() for k, v in vars(dates).items()},
            "n_train": len(split.train), "n_val": len(val), "n_test": len(test),
        })

        results, fitted, uris = [], {}, {}
        for v in VARIANTS:
            train_rows = v.train_rows(split.train)
            with tracker.run(v.name, nested=True):
                model = models.fit(v, train_rows, t.lightgbm)
                scores = score(val[LABEL], models.predict(v, model, val), rainy_val)
                tracker.log_params({"variant": v.name, "candidate": v.candidate, "n_features": len(v.features),
                                    "n_train": len(train_rows),
                                    "train_first": train_rows.index.min().date().isoformat(),
                                    **({} if model is None else t.lightgbm)})
                tracker.log_scores("val", scores)
                if model is not None:
                    uris[v.name] = tracker.log_model(model, list(v.features))
            fitted[v.name] = (v, model)
            results.append(CandidateResult(v.name, scores, v.candidate))
            log.info("%-21s train from %s (n=%d): val MAE %.4f, rainy-gap MAE %s (n=%d)", v.name,
                     train_rows.index.min().date(), len(train_rows), scores.mae,
                     "-" if scores.mae_rain_gap is None else f"{scores.mae_rain_gap:.4f}", scores.n_rain_gap)

        if reset_reason:
            previous = tracker.reset_champion(f"{today} {github_run_url()} commit {git_sha()}: {reset_reason}")
            tracker.set_tags({"champion_reset.reason": reset_reason,
                              "champion_reset.previous_version": previous or "none"})
            log.warning("Champion reset (previous version %s): %s", previous or "none", reset_reason)

        current = champ = None
        if mode == "moving" and (champ := tracker.champion()) is not None:
            if champ.train_end is not None and champ.train_end >= dates.val_start:
                raise LeakageError(f"Champion version {champ.version} trained on targets up to {champ.train_end}, "
                                   f"validation starts {dates.val_start}: comparing would favour it")
            current = CandidateResult(f"champion v{champ.version} ({champ.variant})",
                                      score(val[LABEL], models.predict_booster(champ.model, val), rainy_val))
            tracker.log_scores("current_champion_val", current.validation)

        decision = ChampionPolicy().decide(results, current)
        tracker.log_decision(decision)
        log.info("Decision: %s", decision.reason)

        # Test window: scored only now, after the decision, and never used to choose.
        def test_scores(prefix: str, predictions: pd.Series) -> Scores:
            s = score(test[LABEL], predictions, rainy_test)
            tracker.log_scores(prefix, s)
            log.info("Test MAE %-22s %.4f (n=%d)", prefix, s.mae, s.n)
            return s

        test_scores("persistence_test", models.predict(PERSISTENCE, None, test))  # editorial E3: the reference
        if champ is not None:
            test_scores("current_champion_test", models.predict_booster(champ.model, test))

        if mode == "fixed" or not can_register:
            if decision.candidate is not None:
                v, model = fitted[decision.candidate]
                test_scores("candidate_test", models.predict(v, model, test))
            log.info("%s: decision logged, registry unchanged",
                     "Fixed split" if mode == "fixed" else "Not in GitHub Actions")
        elif decision.promote:
            v, model = fitted[decision.candidate]
            s = test_scores("champion_test", models.predict(v, model, test))
            version = tracker.promote(uris[v.name], {
                "variant": v.name, "snapshot_date": snap.snapshot_date.isoformat(),
                "snapshot_sha256": snap.sha256, "git_sha": git_sha(), "github_run_url": github_run_url(),
                "split": mode,
                "train_end": dates.train_end.isoformat(), "val_mae": f"{decision_mae(results, v.name):.4f}",
            })
            log.info("Registered %s version %s as champion (test MAE %.4f)", t.model_name, version, s.mae)
    return decision


def decision_mae(results: list[CandidateResult], name: str) -> float:
    return next(r.validation.mae for r in results if r.name == name)
