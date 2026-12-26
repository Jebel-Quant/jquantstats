"""``lag`` delays the units, so that it does not create trades of its own."""

from __future__ import annotations

import math
from datetime import date

import polars as pl
import pytest

from jquantstats import Portfolio
from jquantstats.exceptions import UnpricedAssetError

DAYS = [date(2024, 1, day) for day in range(1, 7)]
PRICES = pl.DataFrame(
    {"date": DAYS, "A": [100.0, 110.0, 121.0, 110.0, 100.0, 120.0], "B": [50.0, 50.0, 55.0, 50.0, 45.0, 50.0]}
)


def _hold_from(day: date) -> Portfolio:
    """Buy 5 units of A and 4 of B on *day* and never trade again."""
    units = pl.DataFrame({"date": [day], "A": [5.0], "B": [4.0]})
    return Portfolio.from_position(PRICES, units, aum=1000.0, cost_per_unit=1.0)


def _asset(prices: list[float | None], units: list[float | None]) -> Portfolio:
    """A portfolio of one asset without dates."""
    columns = (pl.DataFrame({"A": pl.Series(values, dtype=pl.Float64)}) for values in (prices, units))
    return Portfolio.from_position(*columns, aum=1000.0)


@pytest.mark.parametrize("n", [1, 2, 4])
def test_lag_equals_buying_later(n: int) -> None:
    """NAV, costs and turnover are those of the same units bought *n* days later."""
    lagged, later = _hold_from(DAYS[0]).lag(n), _hold_from(DAYS[n])
    for frame in ("nav_accumulated", "position_delta_costs", "turnover"):
        actual, expected = (getattr(portfolio, frame) for portfolio in (lagged, later))
        for column in expected.columns[1:]:
            assert actual[column].to_list() == pytest.approx(expected[column].to_list()), (frame, column)


def test_buy_and_hold_by_hand() -> None:
    """A gains 5 x 10 from day 2 to day 6, B nothing, and 9 units are bought once."""
    lagged = _hold_from(DAYS[0]).lag(1)
    assert lagged.nav_accumulated["NAV_accumulated"][-1] == pytest.approx(1050.0)
    assert lagged.position_delta_costs["cost"].sum() == pytest.approx(9.0)
    assert lagged.turnover["turnover"].sum() == pytest.approx(0.75)


@pytest.mark.parametrize(
    ("n", "expected"),
    [(1, [None, None, 5.0, 5.0, None, 5.0]), (-1, [None, 5.0, 5.0, 5.0, None, None])],
)
def test_units_are_kept_over_a_day_without_a_price(n: int, expected: list[float | None]) -> None:
    """The day without a price does not close the position, in either direction."""
    portfolio = _asset([None, 100.0, 100.0, 100.0, None, 100.0], [None, 5.0, 5.0, 5.0, 5.0, 7.0])
    assert portfolio.lag(n).units["A"].to_list() == pytest.approx(expected)


def test_a_closed_position_stays_closed() -> None:
    """An empty cash position on a day with a price is zero, and not the last units."""
    prices, cash = pl.DataFrame({"A": [100.0] * 4}), pl.DataFrame({"A": [500.0, None, math.nan, 300.0]})
    lagged = Portfolio.from_cash_position(prices, cash, aum=1000.0).lag(1)
    assert lagged.units["A"].to_list() == pytest.approx([None, 5.0, 0.0, 0.0])


@pytest.mark.parametrize("price", [0.0, math.inf])
def test_an_unusable_price_is_still_reported(price: float) -> None:
    """The shift does not hide the price behind a position of zero."""
    prices = pl.DataFrame({"A": [100.0, price, 100.0]})
    portfolio = Portfolio.from_cash_position(prices, pl.DataFrame({"A": [500.0, 0.0, 0.0]}), aum=1000.0)
    with pytest.raises(UnpricedAssetError):
        _ = portfolio.lag(1).profit


def test_an_asset_that_is_not_held_may_have_any_price() -> None:
    """Without a position there is nothing to value."""
    portfolio = Portfolio.from_cash_position(
        pl.DataFrame({"A": [100.0, 110.0, 120.0], "B": [1.0, math.inf, 0.0]}),
        pl.DataFrame({"A": [500.0] * 3, "B": [0.0] * 3}),
        aum=1000.0,
    )
    assert portfolio.lag(1).cashposition["B"].to_list() == [None, 0.0, 0.0]
    assert portfolio.lag(1).profits["B"].to_list() == [0.0] * 3
