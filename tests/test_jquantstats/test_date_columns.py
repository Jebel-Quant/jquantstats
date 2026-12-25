"""Dates stored as text or whole numbers must never pass silently for row numbers (issue #1113)."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import polars as pl
import pytest

from jquantstats import Data, Portfolio
from jquantstats.exceptions import InvalidDateColumnError

N = 60
DAYS = [date(2023, 1, 6) + timedelta(weeks=i) for i in range(N)]
RETURNS = [0.01 if i % 3 else -0.012 for i in range(N)]
PRICES = [100.0 + i % 7 for i in range(N)]

PARSED_FORMATS = ["%Y-%m-%d", "%Y/%m/%d", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%SZ"]
REJECTED_FORMATS = ["%d/%m/%Y", "%m/%d/%Y", "%d %b %Y", "%Y%m%d", "%Y-%d-%m", "week %W", "%Y-%m-%d (week %W)"]


def _text(date_format: str) -> list[str]:
    """Format the weekly dates as text."""
    return [day.strftime(date_format) for day in DAYS]


def _portfolio(dates: list[object] | pl.Series, column: str = "date") -> Portfolio:
    """Build a one-asset portfolio over *dates*."""
    return Portfolio.from_cash_position(
        prices=pl.DataFrame({column: dates, "A": PRICES}),
        cash_position=pl.DataFrame({column: dates, "A": [1000.0] * N}),
        aum=1e5,
    )


@pytest.mark.parametrize("date_format", PARSED_FORMATS)
def test_year_first_text_gives_the_statistics_of_real_dates(date_format: str) -> None:
    """Text dates annualise by their real frequency in both entry points."""
    text = _text(date_format)
    expected = Data.from_returns(returns=pl.DataFrame({"date": DAYS, "A": RETURNS})).stats.sharpe()
    parsed = Data.from_returns(returns=pl.DataFrame({"when": text, "A": RETURNS}), date_col="when")
    assert parsed.date_col == ["date"]
    assert parsed.stats.sharpe() == pytest.approx(expected)
    assert _portfolio(text).stats.sharpe() == pytest.approx(_portfolio(DAYS).stats.sharpe())


@pytest.mark.parametrize("date_format", REJECTED_FORMATS)
def test_other_text_is_rejected(date_format: str) -> None:
    """Text whose meaning is unclear raises an error that shows the value."""
    text = _text(date_format)
    with pytest.raises(InvalidDateColumnError, match="year-month-day") as caught:
        Data.from_returns(returns=pl.DataFrame({"when": text, "A": RETURNS}), date_col="when")
    assert (caught.value.frame_name, caught.value.column, caught.value.example) == ("returns", "when", text[0])
    with pytest.raises(InvalidDateColumnError, match="prices"):
        _portfolio(text)
    with pytest.raises(InvalidDateColumnError, match="index"):
        Data(returns=pl.DataFrame({"A": RETURNS}), index=pl.DataFrame({"when": text}))


def test_an_index_without_columns_is_rejected() -> None:
    """An empty index is reported as too short."""
    with pytest.raises(ValueError, match="at least two timestamps"):
        Data(returns=pl.DataFrame({"A": RETURNS}), index=pl.DataFrame())


def test_one_unreadable_value_rejects_the_column() -> None:
    """A single bad date is reported instead of turning into a missing one."""
    with pytest.raises(InvalidDateColumnError):
        _portfolio([*_text("%Y-%m-%d")[:-1], "2024-02-31"])


@pytest.mark.parametrize("column", ["date", "Date"])
def test_whole_numbers_that_look_like_dates_are_rejected(column: str) -> None:
    """``YYYYMMDD`` numbers raise an error that says how to convert them."""
    numbers = [int(text) for text in _text("%Y%m%d")]
    with pytest.raises(InvalidDateColumnError, match="%Y%m%d"):
        Data.from_returns(returns=pl.DataFrame({column: numbers, "A": RETURNS}), date_col=column)
    with pytest.raises(InvalidDateColumnError, match="%Y%m%d"):
        _portfolio(numbers, column)


@pytest.mark.parametrize("start", [0, 20_230_100])
def test_plain_row_numbers_still_work(start: int) -> None:
    """Row numbers stay an undated index, even in the range of dates when some are not valid dates."""
    rows = list(range(start, start + N))
    data = Data.from_returns(returns=pl.DataFrame({"row": rows, "A": RETURNS}), date_col="row")
    assert data.date_col == ["row"]
    assert data.index["row"].to_list() == rows
    assert _portfolio(rows).prices["date"].to_list() == rows


@pytest.mark.parametrize("column", ["Date", "timestamp"])
def test_portfolio_finds_text_dates_under_another_name(column: str) -> None:
    """A text date column does not have to be called ``date``."""
    assert _portfolio(_text("%Y-%m-%d"), column).prices["date"].to_list() == DAYS


def test_portfolio_ignores_text_that_is_not_dates() -> None:
    """A label column in an undated frame is not mistaken for dates."""
    pf = _portfolio(["note"] * N, "label")
    assert pf.prices.columns == ["label", "A"]
    assert pf.data.date_col == ["index"]


def test_every_frame_is_parsed_alike() -> None:
    """Returns, benchmark and risk-free rate may mix text and real dates."""
    text = _text("%Y-%m-%d")
    data = Data.from_returns(
        returns=pl.DataFrame({"date": text, "A": RETURNS}),
        benchmark=pl.DataFrame({"date": DAYS, "B": RETURNS}),
        rf=pl.DataFrame({"date": pl.Series(text, dtype=pl.Categorical), "rf": [0.0] * N}),
        date_col="date",
    )
    assert data.index["date"].to_list() == DAYS


def test_times_are_kept() -> None:
    """Text with times becomes datetimes."""
    pf = _portfolio([datetime(2023, 1, 1, 9) + timedelta(hours=i) for i in range(N)])
    text = pf.prices["date"].dt.strftime("%Y-%m-%d %H:%M:%S")
    assert _portfolio(text).prices["date"].to_list() == pf.prices["date"].to_list()


def test_missing_text_dates_are_left_alone() -> None:
    """A column without a single value gives nothing to judge."""
    empty = pl.Series([None] * N, dtype=pl.String)
    assert _portfolio(empty).prices["date"].null_count() == N
