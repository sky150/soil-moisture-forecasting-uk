"""Validation MAE by soil wetness and by month, on the moving split (MS3 feedback, MS4 summary).

Explains why the champion can lose to persistence on the 60-day test window while it
wins on validation: the models gain on dry days, and on wet days (Nov-Feb) they are only
about as good as persistence. Uses the validation window only; the test window is not
read, so this does not break the model selection rule.

    uv run python notebook/validation_by_wetness.py 2026-12-27   # snapshot date of the run to explain

Needs STORAGE_URI like the pipelines. Trains the same variants with the same settings
as `python -m training train` (deterministic), but logs nothing to MLflow.
"""
from __future__ import annotations

import argparse
from datetime import date

import pandas as pd

from common.config import load_config
from common.features import LABEL
from common.storage import Storage
from common.store import FeatureStore
from training import models
from training.pipeline import split_dates
from training.split import split_by_target_date
from training.variants import VARIANTS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot", type=date.fromisoformat, help="snapshot date YYYY-MM-DD")
    args = ap.parse_args()

    cfg = load_config()
    fs = FeatureStore(Storage(cfg.storage_uri), cfg.station.id, cfg.features.version)
    rows = fs.read_features(args.snapshot).training_rows()
    dates = split_dates(cfg.training, rows, "moving")
    split = split_by_target_date(rows, dates)
    val = split.validation

    errors = pd.DataFrame({
        v.name: (models.predict(v, models.fit(v, v.train_rows(split.train), cfg.training.lightgbm), val)
                 - val[LABEL]).abs()
        for v in VARIANTS
    })
    pd.set_option("display.width", 200)
    print(f"Snapshot {args.snapshot}, validation {dates.val_start}..{dates.val_end} (n={len(val)})")
    print("Overall validation MAE:")
    print(errors.mean().round(4).to_string(), "\n")

    # Three equal groups by the latest observed soil moisture (what is known at issue time).
    wetness = pd.qcut(val["vwc_latest"], 3, labels=["dry", "medium", "wet"])
    by_wetness = errors.groupby(wetness, observed=True).mean().round(2)
    by_wetness.insert(0, "n", wetness.value_counts())
    by_wetness["vwc_latest"] = val["vwc_latest"].groupby(wetness, observed=True).agg(
        lambda s: f"{s.min():.0f}-{s.max():.0f}")
    print("By wetness (vwc_latest terciles):")
    print(by_wetness.to_string(), "\n")

    month = val.index.to_period("M")
    by_month = errors.groupby(month).mean().round(2)
    by_month.insert(0, "n", errors.groupby(month).size())
    print("By month:")
    print(by_month.to_string())


if __name__ == "__main__":
    main()
