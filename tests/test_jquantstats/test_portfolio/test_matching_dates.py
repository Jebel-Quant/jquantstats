"""The dates of positions must be dates of the prices (issue #1135)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest

from jquantstats import Portfolio
from jquantstats.exceptions import DateMismatchError, DuplicateDateError, UnsortedDatesError

N = 5
DATES = [date(2024, 1, 1) + timedelta(days=i) for i in range(N)]
MISMATCHES = {
    "a year later": [d.replace(year=2025) for d in DATES],
    "shifted by a day": [d + timedelta(days=1) for d in DATES],
    "last one differs": [*DATES[:-1], date(2024, 2, 1)],
}


def _frame(values: list[float | None], dates: list | None = DATES) -> pl.DataFrame:
    """Return one asset, with dates unless *dates* is None."""
    columns = {} if dates is None else {"date": dates}
    return pl.DataFrame({**columns, "A": pl.Series(values, dtype=pl.Float64)})


PRICES = _frame([100.0, 110.0, 105.0, 120.0, 118.0])


def _from_costs(prices: pl.DataFrame, frame: pl.DataFrame) -> Portfolio:
    """Pass *frame* as the realised costs."""
    positions = prices.select("date", pl.lit(1000.0).alias("A"))
    return Portfolio(prices=prices, cashposition=positions, aum=1e4, realized_costs=frame)


BUILDERS: dict[str, Callable[[pl.DataFrame, pl.DataFrame], Portfolio]] = {
    "direct": lambda p, f: Portfolio(prices=p, cashposition=f, aum=1e4),
    "cash": lambda p, f: Portfolio.from_cash_position(prices=p, cash_position=f, aum=1e4),
    "position": lambda p, f: Portfolio.from_position(prices=p, position=f, aum=1e4),
    "risk": lambda p, f: Portfolio.from_risk_position(prices=p, risk_position=f, aum=1e4, vola=2),
    "weights": lambda p, f: Portfolio.from_weights(prices=p, weights=f, aum=1e4),
    "costs": _from_costs,
}


@pytest.mark.parametrize("dates", MISMATCHES.values(), ids=MISMATCHES.keys())
@pytest.mark.parametrize("build", BUILDERS.values(), ids=BUILDERS.keys())
def test_rejects_different_dates(build: Callable[..., Portfolio], dates: list[date]) -> None:
    """Every way to build a portfolio rejects a date that the prices do not have."""
    with pytest.raises(DateMismatchError, match=r"which prices does not have|must have the same dates") as caught:
        build(PRICES, _frame([1.0] * N, dates))
    row = caught.value.row
    assert str(dates[row]) in str(caught.value)


@pytest.mark.parametrize("build", list(BUILDERS.values())[:5], ids=list(BUILDERS)[:5])
def test_rejects_reversed_dates(build: Callable[..., Portfolio]) -> None:
    """Positions run from old to new, like prices."""
    with pytest.raises(UnsortedDatesError, match=r"The dates of (cash|risk_)?(position|weights) must be"):
        build(PRICES, _frame([1.0] * N, DATES[::-1]))


@pytest.mark.parametrize("build", BUILDERS.values(), ids=BUILDERS.keys())
def test_rejects_repeated_dates(build: Callable[..., Portfolio]) -> None:
    """A date that occurs twice is an error even if both frames repeat it."""
    repeated = [DATES[0], DATES[1], DATES[1], *DATES[3:]]
    with pytest.raises(DuplicateDateError, match="'prices' contains 2024-01-02 more than once"):
        build(_frame(PRICES["A"].to_list(), repeated), _frame([1.0] * N, repeated))


@pytest.mark.parametrize(
    "dates",
    [
        [datetime(d.year, d.month, d.day) for d in DATES],
        [datetime(d.year, d.month, d.day, tzinfo=UTC) for d in DATES],
        [d.isoformat() for d in DATES],
        None,
    ],
    ids=["datetime", "time zone", "text", "no dates"],
)
@pytest.mark.parametrize("build", list(BUILDERS.values())[:5], ids=list(BUILDERS)[:5])
def test_accepts_the_same_dates_in_another_type(build: Callable[..., Portfolio], dates: list | None) -> None:
    """The dates are compared, not their types, and a frame without dates still works."""
    frame = _frame([1.0] * N, dates)
    expected = build(PRICES, _frame([1.0] * N)).nav_accumulated
    assert build(PRICES, frame).nav_accumulated.equals(expected)


def test_dates_under_another_name_are_compared() -> None:
    """A date column is found whatever it is called."""
    positions = _frame([1.0] * N, MISMATCHES["shifted by a day"]).rename({"date": "Day"})
    with pytest.raises(DateMismatchError):
        Portfolio.from_cash_position(prices=PRICES, cash_position=positions, aum=1e4)


def test_frames_without_dates_still_work() -> None:
    """Row numbers in a column called date are compared like dates."""
    numbers = pl.DataFrame({"date": range(1, N + 1)})
    prices = numbers.hstack(PRICES.select("A"))
    positions = numbers.with_columns(A=1.0)
    assert Portfolio.from_cash_position(prices=prices, cash_position=positions, aum=1e4).nav_accumulated.height == N
    assert Portfolio(prices=PRICES.select("A"), cashposition=positions, aum=1e4).nav_accumulated.height == N


def test_realized_costs_without_dates_are_paired_by_row() -> None:
    """There is nothing to compare then."""
    costs = [0.0, 1.0, 0.0, 2.0, 0.0]
    portfolios = [_from_costs(PRICES, _frame(costs, dates)) for dates in (DATES, None)]
    assert portfolios[0].profit["profit"].to_list() == portfolios[1].profit["profit"].to_list()
