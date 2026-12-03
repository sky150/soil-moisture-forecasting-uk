
= MS3 Summary - Soil Moisture Forecasting
Natalie Sumbo Filipe - https://github.com/sky150/soil-moisture-forecasting-uk

Before I started with the training pipeline, I fixed the feature store first (commit `062faa4`). Every rebuild
now writes a dated snapshot instead of overwriting one file, so a training run can say exactly which data it used.
The ingest also keeps a stored value when the API sends back an empty one, so a short API problem can't delete labels.
All storage paths now live in one class, `FeatureStore` (`src/common/store.py`).

- *Training domain* (`src/training/`, commit `fbfca32`). Four small modules without any I/O, so they are easy to test:
  - `split.py`: splits by target date. Train 2014–2024, validation 2025, test 2026-01-01 to 2026-10-01.
    Overlapping windows raise a `LeakageError`.
  - `variants.py`: the models I compare. `persistence` (baseline), `lgbm_no_fc` (12 COSMOS features) and
    `lgbm_with_fc` (15 features, only rows where the Open-Meteo forecast exists).
  - `metrics.py`: MAE overall and MAE on days with at least 1 mm of rain on d−1 and d (the "rainy gap").
  - `policy.py`: `ChampionPolicy` decides which model becomes champion. It must beat persistence and the current
    champion on 2025. A tie keeps the current champion, so a retrain on the same data doesn't swap models.
- *LightGBM* (`models.py`). Objective `regression_l1`, so it optimises the MAE I report. The parameters are fixed
  and not tuned, because tuning on 2025 would need another window. With `deterministic` and one thread the same
  snapshot gives the same model: my PC, Docker and GitHub Actions all got val MAE 2.1103.
- *MLflow on DagsHub* (`tracking.py`, commit `791054c`). One parent run per training with the snapshot date, path
  and sha256, the git commit and the split, plus one nested run per model. The champion is registered as
  `soil-moisture-balrd` with the alias `champion`. The test MAE is logged only for the promoted model, after the decision.
- *Workflows* (commit `6abb88a`). `daily.yml` runs the forecast snapshot first and then the ingest, hourly from 06:00
  to 12:00 UTC. `train.yml` trains every Monday (or manually). Both run inside the Docker image.
- *Tests.* 53 offline tests (commit `5cf672e`), including an architecture test that checks the layers and an
  end-to-end training run on a local MLflow.

Look at first: `src/training/pipeline.py`, `src/training/policy.py`, `tests/test_training_pipeline.py`.

Key decisions: train from 2014 instead of 2023, because 2023–2024 had no dry period and the model couldn't predict
values as low as 2025 (2018 and 2022 were as dry); the champion is chosen on 2025 only, the test window is never used
to choose; I keep collecting the Open-Meteo forecasts even though the champion doesn't use them, because as-issued
forecasts can't be recreated later.

*Result.* Champion `lgbm_no_fc`: val MAE 2.11 vs persistence 2.23, test MAE 1.96
(Actions run `46303933509`, snapshot 2026-11-29). Training is on `main` since 29.11.2026 (PR \#4).

= Response to reviews
Only the editorial points are answered here; they include the reviewer findings as B1–B3 and A1.

+ *E1 - Make the feature table readable as it was on a given day* - *Changed*
  Each run creates a dated path `features/v1/BALRD/snapshot_date=2026-12-03/features.parquet`. `features/latest.json` points to the newest one with its sha256, and training reads a pinned snapshot and logs its date, path and sha256 in MLflow (commit `062faa4`).

+ *B1 - Half of the training rows have no rain forecast (also A2)* - *Changed*
  The archive for the rain forecast from Open-Meteo starts at 2024-02-05. Therefore most of the training data doesn't have `precip_fc_*` features. First experiment:
  - `lgbm_no_fc`: Model with no forecasting; only COSMOS data (12 features), 729 rows (3829 rows from 2014)
  - `lgbm_with_fc`: Model with forecasting; COSMOS + Open-Meteo (15 features), 331 rows
  During the first experiment I trained both models with data from 2023 to 2024. Results: Persistence 2.23 < lgbm_no_fc 2.30 < lgbm_with_fc 2.51. None of them beat persistence, but no forecasting was still closer (commit `791054c`).

  For the second experiment I remembered that BALRD has data back to 2014. This could be used for lgbm_no_fc. Results: lgbm_no_fc 2.11 < persistence 2.23 < lgbm_with_fc 2.54. Since the model gets more data to train from, it makes sense that the results also get better. I thought about removing the precip features, since they didn't improve the MAE. But lgbm_with_fc only has 331 training rows, all from 2024, a year without a dry period. So it had the same problem lgbm_no_fc had before I added 2014, and the result doesn't show that the forecasts are useless. Keeping them doesn't hurt: the champion doesn't use them, and the forecasts as they were issued can't be fetched again later. Every year adds about 365 rows with a forecast, and train.yml compares the models every Monday. If lgbm_with_fc gets better than the champion, the policy promotes it automatically (commit d64bbae).

+ *B2 - Scheduled runs start late and in no fixed order* - *Partly*
  Ingestion now only runs after the forecast snapshot with `needs: forecast-snapshot` (stores today's forecast as issued), hourly from 06:00 to 12:00 UTC in `daily.yml`. Reruns are safe, because in `src/features/pipeline.py:151` the row gets frozen only once. But GitHub still stalls scheduled runs: since 30.11 only 3 of about 28 runs started, so the rows for 02.12 and 03.12 were not frozen. That's why it's only partly (commit `6abb88a`).

+ *B3 - An empty value from the API replaces a stored one* - *Changed*
  Now instead of replacing rows for every date, I merge the data into the stored table. The newest fetch replaces the old value only if it is not empty, and every kept value is logged (`src/features/pipeline.py:51` `clean.upsert()`; commit `062faa4`).

+ *E2 - Run backfill.yml once in Actions* - *Changed*
  Ran backfill in GitHub Actions to ingest data from 2014 (run `46301905629`).

+ *E3 - Make failures visible* - *Changed*
  Added status badges for daily, train and ci workflows at the top of the README (commit `6abb88a`).

+ *E4 - One read function for MS3* - *Changed*
  Added `FeatureStore.read_features(snapshot_date)` in `src/common/store.py`; the README snippet uses it (commit `062faa4`).

+ *E5 - Housekeeping* - *Changed*
  The notebook now says `config/settings.yaml`, matplotlib moved to a `notebook` dependency group and `feed_probe.yml` is deleted (commit `6abb88a`).

+ *A1 - Corrected observations in training, first values in live* - *Changed*
  The inference row is frozen on the issue day, so live evaluation uses the first values. `notebook/a1_corrections.ipynb` compares the first and the latest fetch per day: 0 of 31 live days changed (any parameter), so training and live see the same values. One month can't rule out a later reprocessing by COSMOS (commit `429a05e`).
