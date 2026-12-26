"""An asset without any returns does not affect the results of the others (issue #1221)."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import polars as pl
import pytest

from jquantstats import Data

DAYS = pl.date_range(date(2024, 1, 1), date(2024, 10, 26), eager=True).alias("date")
RETURNS = np.random.default_rng(4).normal(0.001, 0.01, (len(DAYS), 2))
FUND = pl.DataFrame([DAYS, pl.Series("A", RETURNS[:, 0])])
BENCHMARK = pl.DataFrame([DAYS, pl.Series("B", RETURNS[:, 1])])

ALONE = Data.from_returns(FUND, benchmark=BENCHMARK)
WITH_EMPTY = Data.from_returns(FUND.with_columns(X=pl.lit(None, pl.Float64)), benchmark=BENCHMARK)


def test_full_metrics() -> None:
    """Its correlation is missing, that of the other asset is unchanged."""
    rows = {}
    for name, data in {"alone": ALONE, "with empty": WITH_EMPTY}.items():
        metrics = data.reports.metrics(mode="full")
        rows[name] = metrics.filter(pl.col("Metric") == "Correlation").row(0, named=True)
    assert rows["with empty"]["A"] == rows["alone"]["A"]
    assert rows["with empty"]["X"] is None or math.isnan(rows["with empty"]["X"])


def test_report_before_a_fund_starts() -> None:
    """The data is cut to a period in which X has no returns yet."""
    starts_late = FUND.with_columns(X=pl.when(pl.col("date") >= date(2024, 7, 1)).then("A"))
    data = Data.from_returns(starts_late, benchmark=BENCHMARK).truncate(end=date(2024, 6, 30))
    assert "Correlation" in data.reports.full()


def test_distribution() -> None:
    """All of its lists are empty."""
    result = WITH_EMPTY.stats.distribution()
    assert all(split == {"values": [], "outliers": []} for split in result["X"].values())
    expected = ALONE.stats.distribution()["A"]
    for period, split in result["A"].items():
        for part, values in split.items():
            assert sorted(values) == pytest.approx(sorted(expected[period][part]))


@pytest.mark.parametrize("method", ["outliers", "remove_outliers"])
def test_outliers(method: str) -> None:
    """Nothing is above or below a quantile that does not exist."""
    result = getattr(WITH_EMPTY.stats, method)()
    assert result["X"].is_empty()
    assert result["X"].dtype == pl.Float64
    assert result["A"].equals(getattr(ALONE.stats, method)()["A"])
