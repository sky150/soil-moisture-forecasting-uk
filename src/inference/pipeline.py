"""Inference pipeline: one forecast per target day, from the row frozen on the issue day.

On issue day D the feature pipeline freezes the row for target d = D+1 (`issued/`). This
pipeline loads the registered champion (`models:/<model_name>@champion`), predicts that
row and writes one record per target date (`predictions/`). The record says which model
made the forecast (registry version, variant, git_sha and Actions run of the model) and
which code and run issued it, so every forecast can be traced (editorial B3, E4).

A day without a frozen row gets no forecast (missing-day rule): the record has status
"no_frozen_row" and the reason, read from that day's feature snapshot. Substituting an
older observation would shift every lag and rolling feature, inputs the model was never
trained on. A later run on the same issue day replaces such a record once the row is
frozen; a forecast with status "ok" is never overwritten.

The champion must have been trained on the feature version this pipeline reads (registry
tag `feature_version`); otherwise inference refuses to predict instead of feeding a model
rows it was not trained on. Versions registered before the tag existed were all trained
on v1.

Modes: "live" forecasts today's row (daily.yml, after the row is frozen). "backfill"
forecasts rows frozen on earlier days with today's champion, once, so monitoring has a
history; these records are marked as backfill and are not forecasts issued on the day.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import date, datetime, timedelta, timezone
from typing import Literal

import pandas as pd

from common.runinfo import git_sha, github_run_url
from common.store import FeatureStore, SnapshotNotFound
from training.tracking import Champion

Mode = Literal["live", "backfill"]
OK, NO_FROZEN_ROW = "ok", "no_frozen_row"

log = logging.getLogger(__name__)


class NoChampion(Exception):
    """The registry has no champion, so nothing can be forecast."""


class FeatureVersionMismatch(Exception):
    """The champion was trained on another feature version than the rows inference reads."""


# Champions registered before the feature_version tag existed were all trained on this version.
UNTAGGED_FEATURE_VERSION = "v1"


def champion_feature_version(champion: Champion) -> str:
    return champion.tags.get("feature_version", UNTAGGED_FEATURE_VERSION)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def why_not_frozen(fs: FeatureStore, issue_date: date, target: date) -> str:
    """Why the row for `target` was not frozen on `issue_date`, from that day's feature snapshot."""
    try:
        snap = fs.read_features(issue_date)
    except SnapshotNotFound:
        # Not proof that nothing ran: dated snapshots only exist since 2026-11-29.
        return f"no feature snapshot of {issue_date}, so the reason is not recorded"
    ts = pd.Timestamp(target)
    if ts not in snap.features.index:
        return f"the feature snapshot of {issue_date} has no row for {target}"
    row = snap.features.loc[ts]
    if not row["inference_ok"]:
        latest = target - timedelta(days=2)
        return f"observation of {latest} was not available at the last feature run of {issue_date}"
    if pd.isna(row["precip_fc_gap_sum"]):
        return f"forecast snapshot of {issue_date} missing"
    return "row complete in the snapshot but not frozen"


class ChampionCache:
    """Loads the champion once per run, on first use (a day without a row needs no model)."""

    def __init__(self, load: Callable[[], Champion | None], feature_version: str):
        self._load = load
        self.feature_version = feature_version
        self._champion: Champion | None = None

    def get(self) -> Champion:
        if self._champion is None:
            champion = self._load()
            if champion is None:
                raise NoChampion("The registry has no champion; run train.yml first")
            if (trained_on := champion_feature_version(champion)) != self.feature_version:
                raise FeatureVersionMismatch(
                    f"Champion v{champion.version} was trained on features {trained_on}, inference reads "
                    f"{self.feature_version}: train and promote a model on {self.feature_version} first")
            self._champion = champion
        return self._champion


def _record(target: date, issue_date: date, mode: Mode, status: str, reason: str = "",
            prediction: float = float("nan"), persistence: float = float("nan"),
            champion: Champion | None = None, model_name: str = "") -> pd.DataFrame:
    tags = champion.tags if champion else {}
    return pd.DataFrame({
        "issue_date": [issue_date.isoformat()],
        "status": [status],
        "reason": [reason],
        "prediction": [prediction],
        "persistence": [persistence],
        "mode": [mode],
        "model_name": [model_name if champion else ""],
        "model_version": [champion.version if champion else ""],
        "model_variant": [champion.variant if champion else ""],
        "model_git_sha": [tags.get("git_sha", "")],
        "feature_version": [champion_feature_version(champion) if champion else ""],
        "model_run_url": [tags.get("github_run_url", "")],
        "predicted_at": [utc_now().isoformat()],
        "code_git_sha": [git_sha()],
        "code_run_url": [github_run_url()],
    }, index=pd.DatetimeIndex([pd.Timestamp(target)], name="target_date"))


def predict_day(fs: FeatureStore, champion: ChampionCache, model_name: str, issue_date: date,
                mode: Mode = "live") -> pd.DataFrame | None:
    """Forecast the target of `issue_date` (= issue_date + 1). Returns the written record, or
    None if a forecast already exists."""
    target = issue_date + timedelta(days=1)
    existing = fs.read_prediction(target)
    if existing is not None and existing["status"].iloc[0] == OK:
        log.info("Forecast for %s already issued (%s), not overwritten", target, existing["mode"].iloc[0])
        return None

    if not fs.is_issued(target):
        reason = why_not_frozen(fs, issue_date, target)
        record = _record(target, issue_date, mode, NO_FROZEN_ROW, reason)
        fs.write_prediction(target, record)
        log.warning("No forecast for %s: %s", target, reason)
        return record

    row = fs.read_issued(target)
    champ = champion.get()
    prediction = float(champ.model.predict(row[champ.model.feature_name()])[0])
    record = _record(target, issue_date, mode, OK, prediction=prediction,
                     persistence=float(row["vwc_latest"].iloc[0]), champion=champ, model_name=model_name)
    fs.write_prediction(target, record)
    log.info("Forecast for %s (%s): %.2f %% VWC, persistence %.2f, champion v%s (%s)", target, mode, prediction,
             record["persistence"].iloc[0], champ.version, champ.variant)
    return record


def predict_today(fs: FeatureStore, champion: ChampionCache, model_name: str,
                  today: date | None = None) -> list[pd.DataFrame]:
    """Daily run: forecast tomorrow from the row frozen today, plus any frozen row whose
    target day has not passed and that has no forecast yet.

    The second part covers a run that crosses midnight: ingest froze the row for its
    tomorrow, and predict, starting after 00:00 UTC, would otherwise look a day further.
    The issue date comes from the frozen row, not from this job's clock. Such a forecast
    is still made before its target day is over, from the row frozen on the issue day.
    """
    today = today or utc_now().date()
    open_targets = [t for t in fs.list_issued_dates() if today <= t <= today + timedelta(days=1)]
    issue_dates = sorted({t - timedelta(days=1) for t in open_targets} | {today})
    records = [predict_day(fs, champion, model_name, d, "live") for d in issue_dates]
    return [r for r in records if r is not None]


def backfill(fs: FeatureStore, champion: ChampionCache, model_name: str, today: date | None = None) -> int:
    """Forecast every target from the first frozen row up to (not including) today's target
    that has no record yet, marked "backfill". Today is left to the live run. A past day
    without a row keeps its record: a row is only frozen on its own issue day, so it cannot
    appear later. Returns the number of records written."""
    today = today or utc_now().date()
    issued = fs.list_issued_dates()
    if not issued:
        return 0
    written = 0
    issue_date = issued[0] - timedelta(days=1)
    while issue_date < today:
        if fs.read_prediction(issue_date + timedelta(days=1)) is None:
            written += predict_day(fs, champion, model_name, issue_date, "backfill") is not None
        issue_date += timedelta(days=1)
    return written
