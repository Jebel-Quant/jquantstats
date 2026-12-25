"""An asset that never moves does not affect the metrics of the others (issue #1222)."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import polars as pl
import pytest

from jquantstats import Data

DAYS = pl.date_range(date(2024, 1, 1), date(2024, 6, 30), eager=True).alias("date")
FUND = pl.DataFrame([DAYS, pl.Series("A", np.random.default_rng(4).normal(0.001, 0.01, len(DAYS)))])
ALONE = Data.from_returns(FUND)


@pytest.fixture(params=[0.0, None], ids=["flat", "without returns"])
def data(request: pytest.FixtureRequest) -> Data:
    """The fund next to an asset with only zero, or only empty, returns."""
    return Data.from_returns(FUND.with_columns(X=pl.lit(request.param, pl.Float64)))


@pytest.mark.parametrize("metric", ["rar", "risk_of_ruin"])
def test_only_the_flat_asset_is_nan(data: Data, metric: str) -> None:
    """The metric is a ratio whose denominator is zero for that asset alone."""
    result = getattr(data.stats, metric)()
    assert math.isnan(result["X"])
    assert result["A"] == getattr(ALONE.stats, metric)()["A"]


@pytest.mark.parametrize("row", ["Risk-Adjusted Return", "Risk of Ruin"])
def test_report_rows_keep_the_other_values(data: Data, row: str) -> None:
    """Both rows were blank for all assets."""

    def value(source: Data) -> float | None:
        """Return the value of the fund in this row of the metrics table."""
        metrics = source.reports.metrics(mode="full")
        return metrics.filter(pl.col("Metric") == row)["A"].item()

    assert value(data) is not None
    assert value(data) == value(ALONE)
