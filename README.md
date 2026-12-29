# Soil Moisture Forecasting (COSMOS-UK)

<!-- TODO: replace "#" with the unlisted YouTube/SWITCHtube link (same as in the ILIAS submission) -->
**[Video pitch (3 min)](#)** · **[Live dashboard](https://soil-dashboard-177459890959.europe-west6.run.app)**

[![daily](https://github.com/sky150/soil-moisture-forecasting-uk/actions/workflows/daily.yml/badge.svg)](https://github.com/sky150/soil-moisture-forecasting-uk/actions/workflows/daily.yml)
[![train](https://github.com/sky150/soil-moisture-forecasting-uk/actions/workflows/train.yml/badge.svg)](https://github.com/sky150/soil-moisture-forecasting-uk/actions/workflows/train.yml)
[![ci](https://github.com/sky150/soil-moisture-forecasting-uk/actions/workflows/ci.yml/badge.svg)](https://github.com/sky150/soil-moisture-forecasting-uk/actions/workflows/ci.yml)

**MLflow on DagsHub:** [experiment runs](https://dagshub.com/sky150/soil-moisture-forecasting-uk.mlflow/#/experiments/0) ·
[model registry (`soil-moisture-balrd`, alias `champion`)](https://dagshub.com/sky150/soil-moisture-forecasting-uk.mlflow/#/models/soil-moisture-balrd) ·
[DagsHub repository](https://dagshub.com/sky150/soil-moisture-forecasting-uk)

This live ML system forecasts daily field-scale soil moisture at one agricultural station in the UK's
[COSMOS-UK](https://cosmos.ceh.ac.uk/) network, Balruddery (`BALRD`, Scotland). It ingests soil and weather
observations every day, stores engineered features in a versioned Parquet feature store, and retrains a
LightGBM model every week (MLflow on DagsHub, best model registered as `champion`). Every day the champion
forecasts tomorrow's soil moisture from the feature row frozen that day. A Streamlit dashboard on Google Cloud Run
shows the forecasts next to the measurements that arrive afterwards, and monitors them against persistence.

**Prediction target:** the daily mean volumetric water content `cosmos_vwc` (%).

**Horizon:** *A forecast is issued on day D using data through D−1; the target is the daily mean soil
moisture of D+1; persistence predicts obs(D−1).* In the code a row is indexed by the target date `d = D+1`,
so every feature uses observations dated `≤ d−2`.

## Architecture

![FTI architecture](docs/architecture.svg)

Feature pipeline → feature store (versioned Parquet, GCS) → training pipeline (MS3) → inference + dashboard (MS4).

Why no database, Airflow or Kafka: the data is about one row per day for one station. GitHub Actions already
gives scheduled batch runs next to CI, and object storage with Parquet is enough for a feature store at this size.

## Run it

Requires [uv](https://docs.astral.sh/uv/), a GCS bucket with a service-account key, and, for the image, Docker.

```bash
git clone https://github.com/sky150/soil-moisture-forecasting-uk.git
cd soil-moisture-forecasting-uk
uv sync                      # exact versions from uv.lock (add --group notebook for notebook/)
cp .env.example .env         # set STORAGE_URI (gs://...) and GOOGLE_APPLICATION_CREDENTIALS

uv run python -m features backfill             # COSMOS 2014-01-01 .. yesterday (~10 s)
uv run python -m features forecast-backfill    # archived rain forecasts
uv run python -m features forecast-snapshot    # today's live forecast
uv run python -m features build-features       # rebuild the feature table
uv run python -m training train                # train on the newest finished-day snapshot
uv run python -m training train --snapshot 2026-11-29   # or pin a snapshot
uv run python -m training train --split fixed  # reproduce MS3 (fixed windows, registry untouched)
uv run python -m inference predict             # forecast tomorrow with the champion (the daily job)
uv run python -m inference backfill            # once: forecast earlier frozen rows, marked "backfill"
```

A local training run logs everything to MLflow but does not change the registry: the training code registers a champion
only when it runs in GitHub Actions (`GITHUB_ACTIONS=true`), so every champion comes from a pushed commit and links to
its Actions run. This guards against accidental registration from a laptop; it is not a security boundary.

```bash
uv run pytest                                  # tests, no network needed
```

Other commands: `ingest` (re-fetch the last 7 days, the daily job) and `probe` (feed arrival check).
Configuration: the pipeline definition (station, API URLs, parameters, ranges, feature version) is in
[`config/settings.yaml`](config/settings.yaml); deployment values and credentials (`STORAGE_URI`, `GOOGLE_APPLICATION_CREDENTIALS`,
MLflow) are in `.env`. `STORAGE_URI` is required. The tests need neither: they write to a temporary folder.

With Docker:

```bash
docker build -t soil-pipeline .
docker run --rm --env-file .env -e GOOGLE_APPLICATION_CREDENTIALS=/secrets/key.json \
  -v "$GOOGLE_APPLICATION_CREDENTIALS:/secrets/key.json:ro" soil-pipeline ingest
```

Read the features (this is what the training pipeline does). Each rebuild is saved as a dated snapshot;
pin one so a run can be repeated on the same data:

```python
from datetime import date
from common.config import load_config
from common.features import FEATURE_COLUMNS, LABEL
from common.storage import Storage
from common.store import FeatureStore

cfg = load_config()
fs = FeatureStore(Storage(cfg.storage_uri), cfg.station.id, cfg.features.version)
snap = fs.read_features(date(2026, 11, 22))   # no date: the snapshot latest.json points to
rows = snap.training_rows()                    # is_labelled & inference_ok
train = rows[rows.index < "2025-01-01"]
X, y = train[FEATURE_COLUMNS], train[LABEL]
print(snap.path, snap.sha256)                  # record these with the model
```

## Data and features

Sources: COSMOS-UK API (UKCEH, [Open Government Licence](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/)),
collection `1D`; [Open-Meteo](https://open-meteo.com/) Previous Runs API (CC BY 4.0).
Neither API needs a key (Open-Meteo is free for non-commercial use up to 10,000 calls/day; the pipeline makes a handful).

```
<STORAGE_URI>/
  raw/cosmos/<station>/<year>/fetched_at=<ts>.json     API responses, never modified
  raw/openmeteo/<station>/issued_at=<ts>.json          live forecast as issued
  raw/openmeteo/<station>/archive/...                  archived forecasts
  clean/<station>/observations.parquet                 one row per date, newest non-empty fetch wins
  clean/<station>/forecasts.parquet                    one row per date, first value wins
  features/v1/<station>/snapshot_date=<D>/features.parquet   the feature store, one snapshot per day
  features/latest.json                                 points to the newest snapshot (path, sha256)
  issued/v1/<station>/target_date=<d>.parquet          inference row frozen on the issue day
  predictions/v1/<station>/target_date=<d>.parquet     the forecast for d, or why there is none
  logs/feed_probe.jsonl                                arrival-time probe (MS2, workflow removed)
```

All features are defined once in [`src/common/features.py`](src/common/features.py)
and used by the feature, training and inference pipelines (no training–serving skew). One row per target date `d`;
`L = d−2` is the latest observation available at issue time.

| Column | Definition |
|---|---|
| `vwc_latest` | `obs(L)`; also the persistence forecast |
| `vwc_lag1`, `vwc_lag3`, `vwc_lag7` | `obs(L−1)`, `obs(L−3)`, `obs(L−7)` |
| `vwc_mean3`, `vwc_mean7` | mean soil moisture of the 3 / 7 days ending at `L` |
| `precip_sum3`, `precip_sum7` | rain total of the 3 / 7 days ending at `L` |
| `ta`, `rh`, `stp_tsoil20` | air temperature, humidity, soil temperature at 20 cm on `L` |
| `day_of_year` | of `d` |
| `precip_fc_issue_day`, `precip_fc_target_day`, `precip_fc_gap_sum` | forecast rain for `d−1` and `d` (the two unobserved days), made one day before the issue day |
| `fc_source` | `archive` or `live` |
| `cosmos_vwc` | label `obs(d)`, NaN until observed; `is_labelled` marks rows with a label |
| `inference_ok` | False when `obs(L)` is missing (no forecast issued) |

**Split by target date** (`training.split` in [`config/settings.yaml`](config/settings.yaml)):

- `moving` (default, the weekly retrain): the windows follow the snapshot. Test = the last 60 calendar days up to
  the newest label, validation = the 365 days before, training = everything from 2014 (first observation
  2014-05-16) until then. Each newer snapshot moves all three forward: a new label enters
  the test window first, validation after 60 days and training after about 425 days (training grows by about 7 rows a
  week). The current
  champion is re-scored on the same validation and test rows in every run.
- `fixed` (MS3, `--split fixed`): train 2014–2024, validation 2025, test 2026-01-01 to 2026-10-01. Kept to reproduce
  the MS3 result. It never reads or changes the registry, because a champion trained on newer data has seen 2025.

**Model selection rule:** the champion is chosen only on the validation window. The test window is scored after
the decision and never used to choose or tune; persistence is scored on the same test rows as the reference.
A champion whose training data reaches into the validation window (e.g. after pinning an older snapshot) is
refused with a `LeakageError` instead of being compared.

Variants: `persistence` (baseline), `lgbm_no_fc` (no forecast features, all rows), `lgbm_with_fc` (all features,
rows with a forecast only) and `lgbm_no_fc_since_2024` (no forecast features, the rows of `lgbm_with_fc`). The last
one is a control, never promoted: against `lgbm_with_fc` only the features differ, so the pair shows whether the
rain forecast helps.

**Missing-day rule.** The pipeline never forward-fills or interpolates. A day missing from the API stays NaN in
`clean/` and is retried by the next `ingest` (every run re-fetches 7 days). A feature that needs a missing day is
NaN (rolling windows need every day). If `obs(L)` itself is missing, no forecast is issued: `inference_ok = False`.

**Archived forecasts, and their limits.** For past dates we use Open-Meteo's *Previous Runs* API, which returns what
the forecast said 1 or 2 days before each hour. That is the information that existed at issue time, unlike the
"Historical Forecast" API, which joins the first hours of each model run and is close to observed rain.
Limits: archive data for BALRD starts on 2024-02-05, so 2023 and early 2024 rows have no forecast features (NaN).
Archived values are reconstructed by Open-Meteo and may differ slightly from what an app showed on the day. Truly
live, as-issued forecasts exist only from the day the `forecast-snapshot` job started (2026-10-30).

## Inference

On issue day D, `daily.yml` freezes the row for target d = D+1 and then forecasts it with
`models:/soil-moisture-balrd@champion` ([`src/inference/pipeline.py`](src/inference/pipeline.py)). One record per target
date goes to `predictions/`: the forecast, the persistence value, the model (registry version, variant, `git_sha`,
training run) and the code and run that issued it.

- **No frozen row** (e.g. COSMOS had not published D−1 by the last run of the day): no forecast. The record has status
  `no_frozen_row` and the reason, read from that day's feature snapshot. Putting in an older observation instead would
  shift every lag and rolling feature, inputs the model was never trained on.
- **Reruns:** a forecast is never overwritten. A `no_frozen_row` record of today is replaced if a later run the same day
  finds the row frozen. A run that crosses midnight still forecasts the row frozen the day before (the issue date comes
  from the row, not the clock).
- **Feature version:** inference refuses a champion trained on another feature version (registry tag
  `feature_version`; champions registered before the tag existed were trained on v1).
- **Backfill:** the rows frozen before inference existed (targets 2026-10-31 to 2026-12-29) were forecast once on
  2026-12-29 with champion version 2 (`predict-backfill.yml`, run
  [52538259736](https://github.com/sky150/soil-moisture-forecasting-uk/actions/runs/52538259736)). They are marked
  `mode = backfill`, so they are never mixed up with forecasts issued on the day. The first live forecast is for
  2026-12-30.

## Scheduled workflows

| Workflow | When (UTC) | What |
|---|---|---|
| `ci.yml` | push, pull request | `uv sync --frozen`, `pytest`, `docker build` |
| `daily.yml` | 10:45 and 13:30 (Cloud Scheduler); hourly 06:00–12:00 (GitHub cron, fallback) | job 1 stores the live forecast as issued, then (`needs:`) job 2 re-fetches the last 7 days, upserts, rebuilds features and freezes the row, then job 3 forecasts it with the champion |
| `train.yml` | Monday 14:00, manual | train all variants on the newest finished-day snapshot (moving windows), champion policy, DagsHub MLflow; manual runs can pin a snapshot, choose `fixed`, or reset the champion with a logged `reset_reason` |
| `backfill.yml` | manual | full history + archived forecasts |
| `predict-backfill.yml` | manual, once | forecasts the rows frozen before inference existed, marked `backfill` |

Why an external trigger for `daily.yml`: the inference row of an issue day can only be frozen on that day, and GitHub
started the scheduled runs about once a day at random times, or not at all (no run on 15.12.2026). Google Cloud
Scheduler (same project as the bucket) calls the GitHub API (`workflow_dispatch`) at 10:45 UTC, after yesterday's
COSMOS record has appeared (about 05:00–10:30 UTC, MS2 feed probe), and again at 13:30 UTC in case the first run
failed. It uses a fine-grained token limited to this repository (Actions: read and write). The GitHub cron stays as a
fallback. A row is frozen only once and forecasts are never overwritten, so extra runs change nothing.

All pipeline jobs run inside the Docker image through one reusable workflow (`_pipeline.yml`) and share one
concurrency group, so two jobs never write at the same time.

Storage in Actions: the repository variable `STORAGE_URI` must be `gs://<bucket>/soil-moisture` (jobs fail with a clear
message otherwise), and the secret `GCP_SA_KEY` holds a service-account JSON with Storage Object Admin on the bucket.

MLflow in Actions (training and inference): repository variables `MLFLOW_TRACKING_URI` (here `https://dagshub.com/sky150/soil-moisture-forecasting-uk.mlflow`)
and `MLFLOW_TRACKING_USERNAME`, secret `MLFLOW_TRACKING_PASSWORD` (DagsHub token). Training and inference fail if the URI is
not set, because a run would otherwise go to a local file inside the container and be lost.

## Status

- [x] MS1 proposal ([docs/proposal.pdf](docs/proposal.pdf))
- [x] MS2 feature pipeline (this README, [docs/ms2_summary.pdf](docs/ms2_summary.pdf))
- [x] MS3 training pipeline (LightGBM, MLflow on DagsHub, [docs/ms3_summary.pdf](docs/ms3_summary.pdf))
- [x] MS4 inference pipeline (`src/inference/`, job 3 of `daily.yml`)
- [x] MS4 Streamlit dashboard and monitoring on Cloud Run (`src/dashboard/`, `deploy/deploy_dashboard.sh`)
