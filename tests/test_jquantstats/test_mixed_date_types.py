"""Returns, prices, benchmark and risk-free rate may store their dates differently (#1257)."""

from __future__ import annotations

from datetime import date

import numpy as np
import polars as pl
import pytest

from jquantstats import Data
from jquantstats.exceptions import MissingRiskFreeRateError, TimeZoneMismatchError

DAYS = pl.date_range(date(2024, 1, 1), date(2024, 2, 19), eager=True).alias("date")
TYPES = [pl.Date(), *(pl.Datetime(unit) for unit in ("ms", "us", "ns"))]
ZONED = [pl.Datetime("us", "America/New_York"), pl.Datetime("ns", "America/New_York")]


def _frame(name: str, seed: int, dtype: pl.DataType, *, prices: bool = False) -> pl.DataFrame:
    """Return 50 days of returns or prices, with the dates stored as *dtype*."""
    values = np.random.default_rng(seed).normal(0.001, 0.01, len(DAYS))
    dates = DAYS
    if isinstance(dtype, pl.Datetime):
        dates = DAYS.cast(pl.Datetime(dtype.time_unit)).dt.replace_time_zone(dtype.time_zone)
    return pl.DataFrame({"date": dates, name: 100 * np.cumprod(1 + values) if prices else values})


def _assert_same(data: Data, expected: Data, dtype: pl.DataType) -> None:
    """Require equal values, and the date type of the returns."""
    assert data.index["date"].dtype == dtype
    assert data.returns.equals(expected.returns)
    assert data.benchmark is not None
    assert data.benchmark.equals(expected.benchmark)
    assert data.stats.greeks() == expected.stats.greeks()


@pytest.mark.parametrize(
    ("left", "right"),
    [(a, b) for a in TYPES for b in TYPES] + [(a, b) for a in [pl.Date(), *ZONED] for b in [pl.Date(), *ZONED]],
    ids=str,
)
def test_mixed_types_give_the_same_results(left: pl.DataType, right: pl.DataType) -> None:
    """Every mix gives the values of equal types, from returns and from prices."""

    def build(kind: str, one: pl.DataType, other: pl.DataType) -> Data:
        """Build the data with a benchmark and a risk-free frame of another type."""
        prices = kind == "prices"
        main, benchmark = _frame("A", 1, one, prices=prices), _frame("B", 2, other, prices=prices)
        rf = _frame("rf", 3, other)
        if prices:
            return Data.from_prices(main, benchmark=benchmark, rf=rf)
        return Data.from_returns(main, benchmark=benchmark, rf=rf)

    for kind in ("returns", "prices"):
        _assert_same(build(kind, left, right), build(kind, left, left), left)


def test_pandas_benchmark() -> None:
    """A pandas benchmark fits Polars returns with plain dates."""
    benchmark = _frame("B", 2, pl.Date())
    data = Data.from_returns(_frame("A", 1, pl.Date()), benchmark=benchmark.to_pandas())
    _assert_same(data, Data.from_returns(_frame("A", 1, pl.Date()), benchmark=benchmark), pl.Date())


@pytest.mark.parametrize(("left", "right"), [(pl.Date(), pl.Datetime("ns")), (pl.Datetime("ms"), pl.Date())])
def test_dropped_prices(left: pl.DataType, right: pl.DataType) -> None:
    """A price missing on either side removes the date from both."""

    def gap(frame: pl.DataFrame, row: int) -> pl.DataFrame:
        """Remove the price in *row*."""
        return frame.with_columns(pl.when(pl.int_range(pl.len()) != row).then(pl.exclude("date")))

    prices = gap(_frame("A", 1, left, prices=True), 10)
    mixed, equal = (
        Data.from_prices(prices, benchmark=gap(_frame("B", 2, dtype, prices=True), 20), null_strategy="drop")
        for dtype in (right, left)
    )
    assert mixed.returns.height == len(DAYS) - 3
    _assert_same(mixed, equal, left)


def test_time_zones_match_by_instant() -> None:
    """Two time zones are compared as points in time, not by their local clocks."""
    returns = _frame("A", 1, pl.Datetime("us", "America/New_York"))
    benchmark = _frame("B", 2, pl.Datetime("us", "America/New_York"))
    other = benchmark.with_columns(pl.col("date").dt.convert_time_zone("UTC"))
    expected = Data.from_returns(returns, benchmark=benchmark)
    _assert_same(Data.from_returns(returns, benchmark=other), expected, pl.Datetime("us", "America/New_York"))


def test_a_time_of_day_is_not_the_date() -> None:
    """A datetime at 16:00 is not rounded down to its day."""
    afternoon = _frame("B", 2, pl.Datetime("us")).with_columns(pl.col("date").dt.offset_by("16h"))
    returns = _frame("A", 1, pl.Date())
    with pytest.raises(ValueError, match="No overlapping dates"):
        Data.from_returns(returns, benchmark=afternoon)
    with pytest.raises(MissingRiskFreeRateError):
        Data.from_returns(returns, rf=afternoon.rename({"B": "rf"}))


@pytest.mark.parametrize("zoned_returns", [True, False])
@pytest.mark.parametrize("name", ["benchmark", "rf"])
def test_only_one_time_zone_raises(name: str, zoned_returns: bool) -> None:
    """The error names both inputs, the time zone and the fix."""
    zoned, naive = pl.Datetime("us", "UTC"), pl.Datetime("us")
    returns = _frame("A", 1, zoned if zoned_returns else naive)
    other = _frame("rf", 2, naive if zoned_returns else zoned)
    aware, plain = ("returns", name) if zoned_returns else (name, "returns")
    message = rf"'{aware}' have the time zone UTC, those of '{plain}' have none.*replace_time_zone"
    with pytest.raises(TimeZoneMismatchError, match=message) as caught:
        Data.from_returns(returns, **{name: other})
    assert caught.value.frame_name == name


def test_only_one_time_zone_raises_when_dropping_prices() -> None:
    """The check also applies when missing prices are dropped."""
    prices = _frame("A", 1, pl.Datetime("us"), prices=True)
    benchmark = _frame("B", 2, pl.Datetime("us", "UTC"), prices=True)
    with pytest.raises(TimeZoneMismatchError, match="'prices'"):
        Data.from_prices(prices, benchmark=benchmark, null_strategy="drop")
