"""Every monthly view assigns a return to the calendar month of its date (issue #1163)."""

from __future__ import annotations

import calendar
from datetime import date

import numpy as np
import polars as pl
import pytest

from jquantstats import Data, Portfolio

MONTHS = [name.upper() for name in calendar.month_abbr[1:]]


@pytest.fixture
def dates() -> pl.Series:
    """Return the weekdays of two years, some of which start a month or a year."""
    days = pl.date_range(date(2023, 1, 2), date(2024, 12, 31), eager=True).alias("date")
    return days.filter(days.dt.weekday() <= 5)


@pytest.fixture
def returns(dates: pl.Series) -> np.ndarray:
    """Return one return per date, zero on the first as a portfolio has none there."""
    values = np.random.default_rng(3).normal(0.001, 0.01, len(dates))
    values[0] = 0.0
    return values


@pytest.fixture
def data(dates: pl.Series, returns: np.ndarray) -> Data:
    """Return the returns as Data."""
    return Data.from_returns(pl.DataFrame({"date": dates, "A": returns}))


@pytest.fixture
def expected(dates: pl.Series, returns: np.ndarray) -> list[float]:
    """Compound the returns per calendar month without Polars."""
    factors: dict[tuple[int, int], float] = {}
    for day, value in zip(dates.to_list(), returns, strict=True):
        factors[day.year, day.month] = factors.get((day.year, day.month), 1.0) * (1.0 + value)
    return [factor - 1.0 for factor in factors.values()]


@pytest.fixture
def month_ends(dates: pl.Series) -> list[date]:
    """Return the last date of every month in the data."""
    return list({(day.year, day.month): day for day in dates.to_list()}.values())


def test_monthly_returns_table(data: Data, expected: list[float]) -> None:
    """The table in stats is the reference that the other views have to match."""
    table = data.stats.monthly_returns()["A"]
    assert table.select(MONTHS).to_numpy().ravel().tolist() == pytest.approx(expected)


def test_portfolio_monthly(
    dates: pl.Series, returns: np.ndarray, expected: list[float], month_ends: list[date]
) -> None:
    """Portfolio.monthly matches, in returns, dates, profit and NAV."""
    portfolio = Portfolio.from_cash_position(
        pl.DataFrame({"date": dates, "A": 100.0 * np.cumprod(1.0 + returns)}),
        pl.DataFrame({"date": dates, "A": [1000.0] * len(dates)}),
        aum=1000.0,
    )
    monthly = portfolio.monthly
    assert monthly["returns"].to_list() == pytest.approx(expected)
    assert monthly["date"].to_list() == month_ends
    assert monthly["month"].to_list() == [day.month for day in month_ends]
    assert monthly["NAV_accumulated"].to_list() == pytest.approx((1000.0 + monthly["profit"].cum_sum()).to_list())

    figure = portfolio.plots.monthly_returns_heatmap()
    assert np.array(figure.data[0].z, dtype=float).ravel().tolist() == pytest.approx([100 * x for x in expected])


def test_resample(data: Data, expected: list[float], month_ends: list[date]) -> None:
    """Resampling matches, and survives a second round trip through the table."""
    monthly = data.resample("1mo")
    assert monthly.returns["A"].to_list() == pytest.approx(expected)
    assert monthly.index["date"].to_list() == month_ends
    table = monthly.stats.monthly_returns()["A"]
    assert table.select(MONTHS).to_numpy().ravel().tolist() == pytest.approx(expected)


@pytest.mark.parametrize("chart", ["monthly_returns", "snapshot"])
def test_bar_charts(data: Data, chart: str, expected: list[float], month_ends: list[date]) -> None:
    """The bars match, and are drawn inside their month."""
    bars = [trace for trace in getattr(data.plots, chart)().data if trace.type == "bar"]
    assert len(bars) == 1
    assert list(bars[0].y) == pytest.approx(expected)
    assert [str(x)[:10] for x in bars[0].x] == [day.isoformat() for day in month_ends]


def test_new_year_belongs_to_the_new_year() -> None:
    """A return on 1 January counts towards the year that starts."""
    days = [date(2022, 12, 31), date(2023, 1, 1), date(2023, 12, 31), date(2024, 1, 1)]
    benchmark = pl.DataFrame({"date": days, "M": [0.1, 0.0, 0.0, 0.3]})
    data = Data.from_returns(pl.DataFrame({"date": days, "A": [0.0, 0.1, 0.0, 0.2]}), benchmark=benchmark)
    yearly = data.resample("1y")
    assert yearly.index["date"].to_list() == [date(2022, 12, 31), date(2023, 12, 31), date(2024, 1, 1)]
    assert yearly.returns["A"].to_list() == pytest.approx([0.0, 0.1, 0.2])
    assert yearly.benchmark["M"].to_list() == pytest.approx([0.1, 0.0, 0.3])
