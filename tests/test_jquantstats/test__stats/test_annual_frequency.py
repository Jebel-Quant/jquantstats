"""All years of `annual_breakdown` are annualised alike (issue #1178)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from jquantstats import Data


@pytest.fixture
def data() -> Data:
    """Return data for weekdays, with only two of them in 2022."""
    days = (date(2022, 12, 29) + timedelta(days=i) for i in range(400))
    dates = [day for day in days if day.weekday() < 5]
    returns = np.random.default_rng(0).normal(0.0005, 0.01, (len(dates), 2))
    return Data.from_returns(pl.DataFrame({"date": dates, "A": returns[:, 0], "B": returns[:, 1]}))


@pytest.mark.parametrize("year", [2022, 2023, 2024])
@pytest.mark.parametrize("metric", ["volatility", "sharpe", "calmar"])
def test_years_use_the_overall_frequency(data: Data, year: int, metric: str) -> None:
    """Each year equals the metric of its returns with the frequency of all data."""
    row = data.stats.annual_breakdown().filter(year=year, metric=metric)
    only_year = data.truncate(date(year, 1, 1), date(year, 12, 31))
    expected = getattr(only_year.stats, metric)(periods=data.stats.periods_per_year)
    assert row.select("A", "B").row(0, named=True) == pytest.approx(expected, nan_ok=True)


def test_volatility_by_hand(data: Data) -> None:
    """The two days of 2022 are scaled like the other years."""
    volatility = data.stats.annual_breakdown().filter(year=2022, metric="volatility")["A"][0]
    assert volatility == pytest.approx(data.returns["A"][:2].std() * data.stats.periods_per_year**0.5)


def test_summary_is_unchanged(data: Data) -> None:
    """The summary of all data uses the same frequency as the single metrics."""
    summary = data.stats.summary().filter(metric="sharpe").select("A", "B").row(0, named=True)
    assert summary == pytest.approx(data.stats.sharpe())
