"""Command line for the inference pipeline.

    python -m inference predict     # daily: forecast tomorrow from the row frozen today
    python -m inference backfill    # once: forecast earlier frozen rows, marked "backfill"

The champion comes from the MLflow registry (MLFLOW_TRACKING_URI, see .env.example).
"""
from __future__ import annotations

import argparse
import logging

from common.config import load_config
from common.storage import Storage
from common.store import FeatureStore
from inference import pipeline
from training.tracking import Tracker


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m inference")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("predict", help="forecast tomorrow from the row frozen today")
    sub.add_parser("backfill", help="forecast earlier frozen rows that have no forecast yet")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config()
    fs = FeatureStore(Storage(cfg.storage_uri), cfg.station.id, cfg.features.version)
    name = cfg.training.model_name
    champion = pipeline.ChampionCache(Tracker(None, name).champion, fs.version)
    logging.info("Station %s, storage %s, model %s@champion", cfg.station.id, cfg.storage_uri, name)

    if args.command == "predict":
        pipeline.predict_today(fs, champion, name)
    elif args.command == "backfill":
        logging.info("Backfill: %d records written", pipeline.backfill(fs, champion, name))


if __name__ == "__main__":
    main()
