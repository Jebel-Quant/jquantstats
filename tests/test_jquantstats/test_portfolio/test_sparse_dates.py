"""Positions and weights may skip dates of the prices."""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta

import polars as pl
import polars.testing as pt
import pytest

from jquantstats import Portfolio
from jquantstats.exceptions import (
    DateMismatchError,
    DuplicateDateError,
    RowCountMismatchError,
)

DATES = [date(2024, 1, 1) + timedelta(days=i) for i in range(6)]
PRICES = pl.DataFrame(
    {"date": DATES, "A": [100.0, 110.0, 105.0, 120.0, 118.0, 125.0], "B": [50.0, 51.0, 49.0, 52.0, 53.0, 50.0]}
)
SPARSE = pl.DataFrame({"date": [DATES[1], DATES[4]], "A": [0.5, 0.2], "B": [0.3, None]})
# B has an empty value in the second row, which is zero for cash and risk positions, but keeps units.
KEPT = pl.DataFrame({"date": DATES, "A": [None, 0.5, 0.5, 0.5, 0.2, 0.2], "B": [None, 0.3, 0.3, 0.3, None, None]})
EMPTY = pl.DataFrame({"date": DATES, "A": [None, 0.5, None, None, 0.2, None], "B": [None, 0.3, None, None, None, None]})

POSITIONS: dict[str, Callable[[pl.DataFrame, pl.DataFrame], Portfolio]] = {
    "direct": lambda p, f: Portfolio(prices=p, cashposition=f, aum=1e4),
    "cash": lambda p, f: Portfolio.from_cash_position(prices=p, cash_position=f, aum=1e4),
    "position": lambda p, f: Portfolio.from_position(prices=p, position=f, aum=1e4),
    "risk": lambda p, f: Portfolio.from_risk_position(prices=p, risk_position=f, aum=1e4, vola=2),
}


def _from_weights(prices: pl.DataFrame, weights: pl.DataFrame) -> Portfolio:
    """Build a portfolio with trading costs from weights."""
    return Portfolio.from_weights(prices=prices, weights=weights, aum=1e4, cost_bps=10.0)


ALL = {**POSITIONS, "weights": _from_weights}
every_position = pytest.mark.parametrize("build", POSITIONS.values(), ids=POSITIONS.keys())
every_builder = pytest.mark.parametrize("build", ALL.values(), ids=ALL.keys())


@every_position
def test_positions_are_kept_until_the_next_row(build: Callable[..., Portfolio]) -> None:
    """Skipped dates repeat the last row, including its empty values."""
    kept = KEPT.with_columns(pl.col("B").forward_fill()) if build is POSITIONS["position"] else KEPT
    sparse, full = build(PRICES, SPARSE), build(PRICES, kept)
    pt.assert_frame_equal(sparse.cashposition, full.cashposition)
    pt.assert_frame_equal(sparse.nav_accumulated, full.nav_accumulated)
    assert sparse.profit["profit"].abs().sum() > 0


@pytest.mark.parametrize("empty", [None, math.nan])
@pytest.mark.parametrize("dates", [True, False])
def test_empty_units_are_carried_forward(empty: float | None, dates: bool) -> None:
    """Only a zero closes a position, and nothing is held before the first units."""
    position = pl.DataFrame({"date": DATES, "A": [empty, 5.0, empty, empty, 0.0, empty], "B": [2.0] + [empty] * 5})
    prices = PRICES.with_columns(B=pl.Series([50.0, 51.0, None, 52.0, 53.0, 50.0]))
    if not dates:
        prices, position = prices.drop("date"), position.drop("date")
    units = Portfolio.from_position(prices, position, aum=1e4).units
    assert units["A"].to_list() == [None, 5.0, 5.0, 5.0, 0.0, 0.0]
    assert units["B"].to_list() == [2.0, 2.0, None, 2.0, 2.0, 2.0]


def test_whole_units_are_accepted() -> None:
    """Units may be integers."""
    position = pl.DataFrame({"date": DATES[:2], "A": [1, None], "B": [2, 3]})
    assert Portfolio.from_position(PRICES, position, aum=1e4).units["A"].to_list() == [1.0] * 6


def test_units_are_kept_not_the_cash_amount() -> None:
    """Ten units bought on the second day follow the price."""
    position = pl.DataFrame({"date": [DATES[1]], "A": [10.0], "B": [0.0]})
    portfolio = Portfolio.from_position(prices=PRICES, position=position, aum=1e4)
    assert portfolio.cashposition["A"].to_list() == [None, 1100.0, 1050.0, 1200.0, 1180.0, 1250.0]
    assert portfolio.profit["profit"].sum() == pytest.approx(150.0)


def test_weights_do_not_rebalance_on_skipped_dates() -> None:
    """A skipped date is the same as a row without weights, so the units are held."""
    sparse, full = _from_weights(PRICES, SPARSE), _from_weights(PRICES, EMPTY)
    pt.assert_frame_equal(sparse.units, full.units)
    pt.assert_frame_equal(sparse.nav_accumulated, full.nav_accumulated)
    assert sparse.units["A"][1] == sparse.units["A"][3] != sparse.units["A"][4]


@every_builder
def test_dates_may_have_another_name_and_type(build: Callable[..., Portfolio]) -> None:
    """The dates are compared, and the result has those of the prices."""
    expected = build(PRICES, SPARSE).cashposition
    stamps = [datetime(d.year, d.month, d.day, tzinfo=UTC) for d in SPARSE["date"]]
    for dates in (stamps, [d.isoformat() for d in SPARSE["date"]]):
        frame = SPARSE.with_columns(pl.Series("date", dates)).rename({"date": "Day"})
        pt.assert_frame_equal(build(PRICES, frame).cashposition, expected)


@every_builder
def test_a_date_without_prices_raises(build: Callable[..., Portfolio]) -> None:
    """A date between two prices, or a missing one, is not a date of the prices."""
    for day in (date(2024, 2, 1), None):
        frame = SPARSE.with_columns(pl.Series("date", [DATES[1], day], dtype=pl.Date))
        with pytest.raises(DateMismatchError, match=f"has the date {day} in row 1, which prices does not have"):
            build(PRICES, frame)


@every_builder
def test_repeated_dates_raise(build: Callable[..., Portfolio]) -> None:
    """Two rows for one date are ambiguous."""
    with pytest.raises(DuplicateDateError, match="contains 2024-01-02 more than once"):
        build(PRICES, SPARSE.with_columns(date=pl.lit(DATES[1])))


@every_builder
def test_frames_without_dates_need_the_same_length(build: Callable[..., Portfolio]) -> None:
    """Without dates there is no way to tell which rows are skipped."""
    for prices, frame in ((PRICES, SPARSE.drop("date")), (PRICES.drop("date"), SPARSE)):
        with pytest.raises(RowCountMismatchError):
            build(prices, frame)


@every_position
def test_a_position_is_not_kept_on_days_without_a_price(build: Callable[..., Portfolio]) -> None:
    """It is empty there, also in a row of its own, and continues with the next price."""
    prices = PRICES.with_columns(B=pl.Series([50.0, 51.0, 49.0, None, 53.0, None]))
    held = pl.DataFrame({"date": [DATES[2]], "A": [1.0], "B": [1.0]})
    assert build(prices, held).cashposition["B"].is_null().to_list()[3:] == [True, build is POSITIONS["risk"], True]
    given = build(prices, held.with_columns(date=pl.lit(DATES[3])))
    assert given.cashposition["B"].is_null().to_list()[3:] == [True, build is POSITIONS["risk"], True]


def test_units_end_with_the_prices_like_those_of_weights() -> None:
    """Both ways to hold an asset that stops trading give the same profit."""
    prices = PRICES.with_columns(B=pl.Series([50.0, 51.0, 49.0, None, None, None]))
    day = pl.DataFrame({"date": [DATES[0]]})
    weights = Portfolio.from_weights(prices, day.with_columns(A=0.5, B=0.5), aum=1000.0)
    units = Portfolio.from_position(prices, day.with_columns(A=5.0, B=10.0), aum=1000.0)
    pt.assert_frame_equal(units.units, weights.units)
    pt.assert_frame_equal(units.nav_accumulated, weights.nav_accumulated)
    assert units.units["B"].to_list() == [10.0, 10.0, 10.0, None, None, None]
