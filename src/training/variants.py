"""The candidate models compared on validation (editorial B1, E2).

- persistence:            predicts vwc_latest = obs(d-2). The baseline every model must beat.
- lgbm_no_fc:             LightGBM, COSMOS features only, trained on all rows (from 2014).
- lgbm_with_fc:           LightGBM, COSMOS + forecast-rain features, trained only on rows that
                          have a forecast (archive data starts 2024-02-05).
- lgbm_no_fc_since_2024:  control for E2: COSMOS features only (like lgbm_no_fc), trained on
                          exactly the rows of lgbm_with_fc. Against lgbm_with_fc only the forecast
                          features differ; against lgbm_no_fc only the amount of data. Never
                          promoted: it exists to be compared. "since_2024" names the forecast
                          archive start; the rows are still chosen from the data.

No LightGBM model sees a missing forecast in training: the no_fc models never see the
columns, lgbm_with_fc drops the rows without them. So "forecast missing" can no longer
be a pattern that exists only in training. The rows are chosen from the data, not by a
hard-coded date, so the rule still holds if the archive start changes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd

from common.features import FEATURE_COLUMNS

FORECAST_COLUMNS: tuple[str, ...] = tuple(c for c in FEATURE_COLUMNS if c.startswith("precip_fc_"))
NO_FORECAST_COLUMNS: tuple[str, ...] = tuple(c for c in FEATURE_COLUMNS if c not in FORECAST_COLUMNS)


@dataclass(frozen=True)
class Variant:
    name: str
    kind: Literal["persistence", "lightgbm"]
    features: tuple[str, ...]
    forecast_rows_only: bool   # train only on rows where every forecast column is present
    candidate: bool = True     # False: logged and compared, never promoted

    def train_rows(self, train: pd.DataFrame) -> pd.DataFrame:
        """The training rows this variant learns from."""
        if self.forecast_rows_only:
            return train[train[list(FORECAST_COLUMNS)].notna().all(axis=1)]
        return train


PERSISTENCE = Variant("persistence", "persistence", ("vwc_latest",), forecast_rows_only=False)
LGBM_NO_FC = Variant("lgbm_no_fc", "lightgbm", NO_FORECAST_COLUMNS, forecast_rows_only=False)
LGBM_WITH_FC = Variant("lgbm_with_fc", "lightgbm", tuple(FEATURE_COLUMNS), forecast_rows_only=True)
LGBM_NO_FC_SINCE_2024 = Variant("lgbm_no_fc_since_2024", "lightgbm", NO_FORECAST_COLUMNS, forecast_rows_only=True,
                                candidate=False)

VARIANTS: tuple[Variant, ...] = (PERSISTENCE, LGBM_NO_FC, LGBM_WITH_FC, LGBM_NO_FC_SINCE_2024)
