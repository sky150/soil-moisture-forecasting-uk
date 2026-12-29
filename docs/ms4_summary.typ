#set page(margin: 2cm)
#set text(size: 10pt)
#show link: underline

= MS4 Summary - Soil Moisture Forecasting
Natalie Sumbo Filipe - https://github.com/sky150/soil-moisture-forecasting-uk

= What changed in MS4
Live dashboard: #link("https://soil-dashboard-177459890959.europe-west6.run.app")[soil-dashboard-177459890959.europe-west6.run.app]
\ Video pitch: _link follows_ (also at the top of the README).

The numbers in this part are from 29.12.2026.

== Inference pipeline
`python -m inference predict` (`src/inference/`) is job 3 of `daily.yml`, after the forecast snapshot and the
ingest. It loads `models:/soil-moisture-balrd@champion` from the MLflow registry on DagsHub, reads the feature row
frozen on the issue day (`issued/v1/BALRD/`) through the `FeatureStore` and writes one record per target day to
`predictions/v1/BALRD/target_date=<d>.parquet`. The record holds the forecast, the persistence value, the model
version, variant, `git_sha` and training run, the feature version, and the commit and Actions run of the inference
code. A successful record is never overwritten. Inference stops if the champion was trained on another feature version
than the store (commits `555ed1d`, `7b1ade0`; 13 tests in `tests/test_inference.py`).

*A day without a frozen row* gets no forecast. Its record has the status `no_frozen_row` and the reason, for example
"observation of 2026-12-26 was not available at the last feature run of 2026-12-27". This settles the open point of E1
(below): I did not build a fallback, because an older observation would shift every lag and the persistence value by a
day, and the model was not trained for that.

*Backfill:* the frozen rows from before the inference pipeline existed were forecast once by the current champion
(version 2) and are marked `backfill`
(#link("https://github.com/sky150/soil-moisture-forecasting-uk/actions/runs/52538259736")[run `52538259736`]):
49 forecasts and 11 days without a row (the 11 days of E1). The first live forecast is for 30.12.2026: 38.97 % against
36.8 % for persistence
(#link("https://github.com/sky150/soil-moisture-forecasting-uk/actions/runs/52538985944")[run `52538985944`]).

== Dashboard
A Streamlit app (`src/dashboard/`) on Google Cloud Run in `europe-west6`, the region of the bucket. It reads the
forecast records, the observations and `features/latest.json` through the same `FeatureStore` as the pipelines, and it
needs no MLflow access: the model version it shows comes from the record of the newest forecast, so it is the model
that made that forecast. The service runs as the service account `soil-dashboard`, which can only read the bucket and
has no key. `deploy/deploy_dashboard.sh` builds `deploy/dashboard/Dockerfile` with Cloud Build and deploys it; the
image uses the same base and `uv.lock` as the pipeline image (commits `d91dd55`, `24f8b92`).

The *Forecast* tab shows the newest forecast with the measurement, persistence and the model version, the forecasts
next to the measurements of the last 30 to 365 days, and a drawn map of the field the probe measures (about 200 m
around it), coloured by how much wetter or drier the soil is than usual for the time of year (median of the same time
of year, ±15 days, in all years). The day row under the map and a Play button go through the last 90 days to tomorrow's forecast.

*Deviation from the proposal:* the proposal planned a Docker Space on Hugging Face. Hugging Face now runs Docker Spaces
only with a paid subscription (the API answered "402 Payment Required"). Cloud Run is in the same project as the bucket,
which the course allows ("GCP/HuggingFace"), and it starts only when someone opens the page.

== Monitoring
The *Monitoring* tab compares each forecast with the measurement of its target day, which arrives about two days
later. It shows:
- *Error* against persistence (MAE, the difference in %, the scored days, a rolling MAE over 14 forecasts). Live and
  backfill forecasts are scored separately.
- *Data and pipeline:* the newest measurement, when the feature pipeline last ran, when the last forecast was written,
  and how many of the last 30 target days have a forecast.
- *Details:* the bias (mean of forecast minus measurement) and the inputs of the last 30 days against the same dates in
  each earlier year (drift and missing days).

*What it shows now:* no live forecast has been scored yet (the first is 30.12). The 48 scored backfill forecasts of the
last 90 days have an MAE of 2.57 against 2.21 for persistence, 16 % worse. The bias is −2.46: the model forecasts too
dry. The last 30 days were warmer than in any of the 12 earlier years (air temperature 6.2 °C, earlier years 2.6 to
6.1 °C). So the success criterion of the proposal (at least 10 % better than persistence) is not met on this winter.
This matches the test result of run B (E3). The warm December may explain part of it, but I have not shown that.

== Code and tests
94 tests (`uv run pytest`), 23 of them for inference and the dashboard. The pipelines run in the Docker image of MS3;
the dashboard has its own image with the extra `dashboard` dependency group, pinned in `uv.lock`.

= Response to MS3 reviews
Every point of the editorial summary from 17.12.2026, in its order, with a status and the commits. Results come
from these runs on GitHub Actions (MLflow on DagsHub):

#table(
  columns: (auto, auto, auto, auto),
  align: left,
  [*Run*], [*What*], [*Actions*], [*MLflow parent run*],
  [A], [`split: fixed` (MS3 windows), 28.12.2026],
  link("https://github.com/sky150/soil-moisture-forecasting-uk/actions/runs/52401745180")[`52401745180`],
  link("https://dagshub.com/sky150/soil-moisture-forecasting-uk.mlflow/#/experiments/0/runs/0513c7657c4b4b6c9e1e80c63ab86c1a")[`0513c765…`],
  [B], [`split: moving`, champion reset, 28.12.2026],
  link("https://github.com/sky150/soil-moisture-forecasting-uk/actions/runs/52402236728")[`52402236728`],
  link("https://dagshub.com/sky150/soil-moisture-forecasting-uk.mlflow/#/experiments/0/runs/c520fe81d3f84372b763b9315be000c5")[`c520fe81…`],
  [C], [weekly schedule, 28.12.2026],
  link("https://github.com/sky150/soil-moisture-forecasting-uk/actions/runs/52410463728")[`52410463728`],
  link("https://dagshub.com/sky150/soil-moisture-forecasting-uk.mlflow/#/experiments/0/runs/943add952f104a28b820a60b69b68011")[`943add95…`],
)
All three trained on the code of commit `b0486f0` (`main`) and the snapshot of 2026-12-27.

== Must

1. *A1 - The weekly retrain always sees the same data (also B1)* - *Changed* \
  The windows are no longer fixed dates. With `training.split: moving` (`config/settings.yaml`) they are computed
  from the snapshot (`moving_dates()` in `src/training/split.py`): test = the last 60 days up to the newest label,
  validation = the 365 days before, training = everything from 2014 until then. Each newer snapshot moves all three
  forward: a new label enters the test window first, moves into validation after 60 days and into training after
  about 425 days, so the training set grows by about 7 rows a week and no label stays unused. The current champion is scored again on the same validation and
  test rows in every run. I followed reviewer B's proposal and kept the MS3 split from reviewer A's: `--split fixed`
  reproduces MS3 and never reads or changes the registry, because a newer champion has already seen 2025. Tests check
  that a snapshot one week newer gives exactly 7 more training rows with the same window sizes
  (`tests/test_training_domain.py`, `tests/test_training_pipeline.py`). The README now describes both splits
  (commit `c04076d`).

  *The frozen 2026 test result*, reported once before these months move into training (run A):
  #table(
    columns: (auto, auto, auto),
    align: (left, right, right),
    [*Model*], [*Validation 2025*], [*Test 2026-01-01 to 2026-10-01*],
    [persistence], [2.2340], [2.1657],
    [`lgbm_no_fc` (MS3 champion)], [2.1103], [1.9552],
  )
  The fixed split gives exactly the MS3 numbers. With the moving windows (run B), `lgbm_no_fc` trains on 4,128 rows
  instead of 3,829 and `lgbm_with_fc` on 630 instead of 331.

2. *B3 - The champion cannot be traced to a commit* - *Changed* \
  *Correction of my MS3 summary:* I wrote that the champion came from Actions run `46303933509`. That is wrong. That run
  logged "does not beat current champion" and registered nothing. Version 1 was trained on my laptop, and its
  `git_sha` `177ee5c` was never pushed.
  Fix: the training code registers a champion only when it runs in GitHub Actions (it checks `GITHUB_ACTIONS`). A
  local run trains and logs its decision but leaves the registry unchanged. This is a safeguard against registering
  from my laptop by accident, not a security boundary: the variable can be set by hand, and anyone with the DagsHub
  token could register a model directly. A reset is a deliberate step with a reason: the `reset_reason` input of `train.yml`
  removes the alias and logs the reason on the run and on the registered model (commit `c220a56`). I used it once
  in run B ("Version 1 was trained locally; its git_sha is not on GitHub"). Run B registered `lgbm_with_fc` as
  version 2 from commit `b0486f0` on `main`; the version's tags include the commit and the link to its Actions
  run. The README has the real links next to the badges: the
  #link("https://dagshub.com/sky150/soil-moisture-forecasting-uk.mlflow/#/experiments/0")[experiment] and the
  #link("https://dagshub.com/sky150/soil-moisture-forecasting-uk.mlflow/#/models/soil-moisture-balrd")[model registry]
  (commit `e8d6a90`).

3. *E1 - The daily job that freezes the inference rows rarely starts* - *Changed* \
  Google Cloud Scheduler (same project as the bucket) now starts `daily.yml` through the GitHub API
  (`workflow_dispatch`) at 10:45 UTC, after yesterday's COSMOS record has arrived, and again at 13:30 UTC in case the
  first run fails. A second run changes nothing, because a row is frozen only once. It uses a fine-grained token
  limited to this repository. The GitHub cron stays as a fallback. The first scheduled run started at 10:45:03 UTC on
  29.12.2026 and froze the row for 30.12
  (#link("https://github.com/sky150/soil-moisture-forecasting-uk/actions/runs/52503802613")[run `52503802613`]).
  `train.yml` had the same problem (on 15.12 it started on Tuesday, on 28.12 at 23:41), so a third job starts it on
  Monday at 14:00 UTC. Documented in `daily.yml` and the README (commit `c220a56`).

  *Rows that were not frozen:* 11 of 61 target days from 31.10 to 30.12.2026 have no row in `issued/v1/BALRD/`.
  I checked each against the run logs. There are two reasons:
  - *COSMOS published late* (targets 03.11, 10.11, 15.11, 16.11, 17.11, 23.11, and probably 07.12 and 28.12). On the
    issue day the forecast was stored, but the observation of the day before was not there yet, so the row was
    incomplete and nothing was issued (the missing-day rule). The feed probe still said "not present" in the evening
    of the issue day (02.11 at 20:39, 09.11 at 18:29, 14, 15 and 16.11 at about 21:00, 22.11 at 18:20). For 07.12 and
    28.12 there was only one run (14:55 and 12:22), and the probe no longer ran. COSMOS has all these days now.
    Every one of these issue days is a Saturday, Sunday or Monday, so COSMOS seems to publish weekend observations
    late. That is a pattern in eight cases, not a confirmed cause.
  - *GitHub did not run on time* for 02.12 (no run on 01.12), 03.12 (the only run on 02.12 was at 00:45, before
    COSMOS publishes) and 16.12 (no run on 15.12). This is what Cloud Scheduler fixes.

  *Still open:* Cloud Scheduler fixes only the timing on GitHub. When COSMOS publishes the observation after the last
  run of the issue day, there is still no forecast for that day. "No observation, no forecast" is a deliberate rule,
  but it limits availability. A fallback must not simply put in an older observation: every lag, rolling feature and
  the persistence value would shift by a day, so the model would get inputs it was not trained on. It needs either a
  model trained and evaluated for the longer gap, or a forecast marked as a persistence fallback. Decided in MS4: no
  fallback, the day gets a record with the reason (see Inference pipeline above).

== Should

4. *B2 - A registry error looks like "no champion"* - *Changed* \
  `Tracker.champion()` (`src/training/tracking.py`) first reads the registered model. It returns `None` only when the
  model does not exist or has no `champion` alias. Every other error fails the run. I do not catch the error of
  `get_model_version_by_alias`, because MLflow reports a missing alias with the general code
  `INVALID_PARAMETER_VALUE`, which also covers other errors. Tests cover "no model", "no alias" and a simulated 503 on
  both registry calls (commit `c04076d`).

5. *E2 - The B1 experiment compares two things at once* - *Changed* \
  New variant `lgbm_no_fc_since_2024`: the features of `lgbm_no_fc` (COSMOS only) on exactly the rows of
  `lgbm_with_fc` (from 2024-02-05, when the forecast archive starts). Against `lgbm_with_fc` only the forecast
  features differ. It is logged in every run but never promoted (commits `c04076d`, `d2e5333`).
  #table(
    columns: (auto, auto, auto),
    align: (left, right, right),
    [*Validation MAE*], [*Run A (fixed, 331 rows)*], [*Run B (moving, 630 rows)*],
    [`lgbm_with_fc`], [2.5368], [1.9159],
    [`lgbm_no_fc_since_2024`], [2.8662], [2.1447],
    [`lgbm_no_fc` (all rows from 2014)], [2.1103], [2.0165],
  )
  On the same rows the forecast helps in both splits. In MS3, `lgbm_no_fc` beat `lgbm_with_fc` anyway. Its extra
  advantage fits its larger and longer training set (3,829 rows from 2014, with dry years such as 2018 and 2022,
  against 331 rows from 2024), but the experiment cannot tell whether the number of rows or the period caused it.
  With the moving windows `lgbm_with_fc` also gets 2025 (a year with a dry period) and wins on validation, so it is
  the champion now.

== Could

6. *E3 - Persistence on the test window* - *Changed* \
  Every run logs `persistence_test_mae` on the same test rows as the champion (commit `c04076d`). For MS3 the
  1.96 now has its reference: 2.17 (run A). In run B the new champion loses on the last 60 days: 2.2031 against
  1.9283 for persistence. The test window was not used to decide (model selection rule). To understand it I split
  the validation window by how wet the soil was, using validation data only
  (`notebook/validation_by_wetness.py`, commit `e8d6a90`). It ran on the bucket snapshot of run B (2026-12-27); its
  overall validation MAEs match run B exactly, and the full output is in
  `docs/validation_by_wetness_2026-12-27.txt`:
  #table(
    columns: (auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right),
    [*Soil (validation, 122/122/121 days)*], [*VWC (%)*], [*persistence*], [*`lgbm_no_fc`*], [*`lgbm_with_fc`*],
    [*`lgbm_no_fc_since_2024`*],
    [dry], [17-30], [2.13], [1.82], [1.64], [2.11],
    [medium], [30-37], [2.23], [1.90], [1.84], [1.91],
    [wet], [37-49], [2.39], [2.33], [2.27], [2.41],
  )
  The models gain most on dry days. On wet days they are only about as good as persistence. The test window
  (27.10 to 25.12.2026) is wet winter, and persistence was unusually good there (1.93, lower than in any winter month of
  validation). On this window the champion did lose to persistence. But 60 wet days are not enough to say how it does on
  new data in general. The wetness table offers a plausible explanation (on wet days the models are only about as good
  as persistence), not a proof. The dashboard now monitors it (see Monitoring above).

7. *E4 - Summary claims* - *Changed* \
  Every result above names its run (table at the top), and every training run now logs the link to its Actions run
  (MLflow parameter `github_run_url`, also a tag on each registered version; commit `c220a56`). In MS3 (B1) I wrote
  that the policy promotes `lgbm_with_fc` automatically once it gets better. That was planned, not built: the windows
  were fixed, so it could not happen. It is built now (A1), and in run B the policy chose `lgbm_with_fc`. The run on
  the weekly schedule (run C) kept version 2 because the data and the result were the same (a tie keeps the
  champion).
