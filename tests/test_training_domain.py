"""Training domain without I/O: split, champion policy, metrics, variants (editorial B1, E1)."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from common.features import FEATURE_COLUMNS
from training.metrics import Scores, rain_in_gap, score
from training.policy import CandidateResult, ChampionPolicy, MissingBaseline
from training.split import LeakageError, SplitDates, split_by_target_date
from training.variants import FORECAST_COLUMNS, LGBM_NO_FC, LGBM_WITH_FC

DATES = SplitDates(date(2023, 1, 1), date(2024, 12, 31), date(2025, 1, 1), date(2025, 12, 31),
                   date(2026, 1, 1), date(2026, 10, 1))


def daily_rows(start="2022-12-01", end="2026-11-30"):
    idx = pd.date_range(start, end, name="date")
    return pd.DataFrame({"x": np.arange(len(idx), dtype=float)}, index=idx)


# ------------------------------------------------------------------ split
def test_split_windows_do_not_overlap_and_cover_the_config():
    s = split_by_target_date(daily_rows(), DATES)
    assert (s.train.index.min(), s.train.index.max()) == (pd.Timestamp("2023-01-01"), pd.Timestamp("2024-12-31"))
    assert (s.validation.index.min(), s.validation.index.max()) == (pd.Timestamp("2025-01-01"),
                                                                    pd.Timestamp("2025-12-31"))
    assert (s.test.index.min(), s.test.index.max()) == (pd.Timestamp("2026-01-01"), pd.Timestamp("2026-10-01"))
    assert s.train.index.max() < s.validation.index.min() < s.test.index.min()


def test_rows_outside_the_windows_are_in_no_split():
    s = split_by_target_date(daily_rows(), DATES)
    used = s.train.index.union(s.validation.index).union(s.test.index)
    assert pd.Timestamp("2022-12-31") not in used  # before train_start
    assert pd.Timestamp("2026-10-02") not in used  # after test_end: live period


@pytest.mark.parametrize("dates", [
    # validation starts inside training
    (date(2023, 1, 1), date(2025, 1, 1), date(2025, 1, 1), date(2025, 12, 31), date(2026, 1, 1), date(2026, 10, 1)),
    # test before validation
    (date(2023, 1, 1), date(2024, 12, 31), date(2025, 1, 1), date(2025, 12, 31), date(2025, 6, 1), date(2026, 10, 1)),
    # empty training window (end before start)
    (date(2024, 1, 1), date(2023, 1, 1), date(2025, 1, 1), date(2025, 12, 31), date(2026, 1, 1), date(2026, 10, 1)),
])
def test_overlapping_windows_raise_leakage_error(dates):
    with pytest.raises(LeakageError):
        SplitDates(*dates)


# ------------------------------------------------------------------ champion policy
def result(name, mae):
    return CandidateResult(name, Scores(n=365, mae=mae, n_rain_gap=0, mae_rain_gap=None))


# (models: name -> validation MAE, current champion MAE or None, promote?, chosen candidate)
POLICY_CASES = [
    pytest.param({"lgbm": 2.30}, None, False, "lgbm", id="worse than persistence"),
    pytest.param({"lgbm": 2.23}, None, False, "lgbm", id="tie with persistence is not better"),
    pytest.param({"lgbm": 2.11}, None, True, "lgbm", id="beats persistence, no champion yet"),
    pytest.param({"lgbm": 2.11}, 2.00, False, "lgbm", id="worse than current champion"),
    pytest.param({"lgbm": 2.11}, 2.11, False, "lgbm", id="tie with champion keeps champion"),
    pytest.param({"lgbm": 2.11}, 2.20, True, "lgbm", id="beats persistence and champion"),
    pytest.param({"a": 2.20, "b": 2.10}, None, True, "b", id="lowest MAE among candidates"),
    pytest.param({}, None, False, None, id="only the baseline"),
]


@pytest.mark.parametrize("models, champion_mae, promote, candidate", POLICY_CASES)
def test_champion_policy(models, champion_mae, promote, candidate):
    results = [result("persistence", 2.23)] + [result(n, m) for n, m in models.items()]
    current = None if champion_mae is None else result("champion", champion_mae)
    decision = ChampionPolicy().decide(results, current)
    assert (decision.promote, decision.candidate) == (promote, candidate)
    assert decision.reason  # every decision says why (logged as an MLflow tag)


def test_policy_without_persistence_raises():
    with pytest.raises(MissingBaseline):
        ChampionPolicy().decide([result("lgbm", 1.0)])


# ------------------------------------------------------------------ metrics
def test_rain_in_gap_threshold_and_unknown_rain():
    gap = pd.Series([0.0, 0.99, 1.0, 5.0, np.nan])
    assert rain_in_gap(gap).tolist() == [False, False, True, True, False]  # NaN counts as dry


def test_score_overall_and_on_rainy_days():
    idx = pd.date_range("2025-01-01", periods=4)
    y = pd.Series([30.0, 30.0, 30.0, 30.0], index=idx)
    pred = pd.Series([31.0, 29.0, 34.0, 30.0], index=idx)
    rainy = pd.Series([False, False, True, False], index=idx)
    s = score(y, pred, rainy)
    assert (s.n, s.mae, s.n_rain_gap, s.mae_rain_gap) == (4, 1.5, 1, 4.0)


def test_score_without_rainy_days_has_no_rain_gap_mae():
    idx = pd.date_range("2025-01-01", periods=2)
    s = score(pd.Series([1.0, 2.0], index=idx), pd.Series([1.0, 2.0], index=idx), pd.Series(False, index=idx))
    assert s.mae_rain_gap is None


# ------------------------------------------------------------------ variants (B1)
def test_no_fc_variant_uses_no_forecast_column():
    assert not set(LGBM_NO_FC.features) & set(FORECAST_COLUMNS)
    assert set(LGBM_NO_FC.features) | set(FORECAST_COLUMNS) == set(FEATURE_COLUMNS)


def test_with_fc_variant_never_trains_on_a_missing_forecast():
    idx = pd.date_range("2024-02-03", periods=4)
    rows = pd.DataFrame({c: 1.0 for c in FORECAST_COLUMNS}, index=idx)
    rows.iloc[0] = np.nan                                # no forecast at all
    rows.iloc[1, rows.columns.get_loc("precip_fc_gap_sum")] = np.nan  # one forecast column missing
    kept = LGBM_WITH_FC.train_rows(rows)
    assert list(kept.index) == list(idx[2:])
    assert LGBM_NO_FC.train_rows(rows).equals(rows)       # the model without forecasts keeps every row
