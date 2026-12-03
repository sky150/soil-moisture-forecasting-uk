"""Dated feature snapshots (editorial E1): a pinned snapshot reads the same bytes later."""
import hashlib
from datetime import date

import pandas as pd
import pytest

from common.storage import Storage
from common.store import FeatureStore, SnapshotNotFound
from training.pipeline import last_completed_snapshot

DAY1, DAY2 = date(2026, 11, 28), date(2026, 11, 29)


def table(value):
    idx = pd.date_range("2026-11-01", periods=3, name="date")
    return pd.DataFrame({"vwc_latest": [value] * 3, "is_labelled": [True, True, False],
                         "inference_ok": [True, False, True]}, index=idx)


@pytest.fixture
def fs(tmp_path):
    return FeatureStore(Storage(str(tmp_path)), "BALRD", "v1")


def test_pinned_snapshot_is_unchanged_after_a_newer_build(fs):
    fs.write_features(table(30.0), DAY1, {})
    first = fs.read_features(DAY1)
    fs.write_features(table(99.0), DAY2, {})  # the next day's rebuild

    again = fs.read_features(DAY1)
    assert again.sha256 == first.sha256
    pd.testing.assert_frame_equal(again.features, first.features)
    assert (again.features["vwc_latest"] == 30.0).all()


def test_latest_json_points_to_the_newest_snapshot_with_its_hash(fs):
    fs.write_features(table(30.0), DAY1, {})
    path = fs.write_features(table(31.0), DAY2, {"rows": 3})
    assert path == "features/v1/BALRD/snapshot_date=2026-11-29/features.parquet"
    assert fs.latest_snapshot_date() == DAY2
    latest = fs.read_features()  # no date: follows latest.json
    assert latest.snapshot_date == DAY2
    assert latest.sha256 == hashlib.sha256(fs.storage.read_bytes(path)).hexdigest()


def test_same_day_rebuild_replaces_that_days_snapshot(fs):
    fs.write_features(table(30.0), DAY1, {})
    fs.write_features(table(32.0), DAY1, {})
    assert fs.list_snapshot_dates() == [DAY1]
    assert (fs.read_features(DAY1).features["vwc_latest"] == 32.0).all()


def test_missing_snapshot_raises(fs):
    with pytest.raises(SnapshotNotFound):
        fs.read_features(DAY1)  # nothing written, no latest.json either
    fs.write_features(table(30.0), DAY1, {})
    with pytest.raises(SnapshotNotFound):
        fs.read_features(date(2020, 1, 1))


def test_training_rows_need_a_label_and_a_persistence_value(fs):
    fs.write_features(table(30.0), DAY1, {})
    rows = fs.read_features(DAY1).training_rows()
    assert list(rows.index) == [pd.Timestamp("2026-11-01")]


def test_training_uses_the_newest_finished_day_not_today(fs):
    fs.write_features(table(30.0), DAY1, {})
    fs.write_features(table(31.0), DAY2, {})
    assert last_completed_snapshot(fs, today=DAY2) == DAY1  # today's snapshot can still change
    assert last_completed_snapshot(fs, today=date(2026, 11, 30)) == DAY2
    with pytest.raises(SnapshotNotFound):
        last_completed_snapshot(fs, today=DAY1)


def test_raw_cosmos_fetches_come_back_oldest_first(fs):
    fs.write_raw_cosmos(2026, "20261101T080000Z", {"n": 2})
    fs.write_raw_cosmos(2026, "20261031T080000Z", {"n": 1})
    fs.write_raw_cosmos(2025, "20261031T080000Z", {"n": 0})  # other year: not included
    assert fs.read_raw_cosmos(2026) == [("20261031T080000Z", {"n": 1}), ("20261101T080000Z", {"n": 2})]
    assert fs.read_raw_cosmos(2014) == []
