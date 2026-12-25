"""Unusable prices and positions raise instead of changing the P&L (issue #1136)."""

from __future__ import annotations

import math
from datetime import date, timedelta

import polars as pl
import pytest

from jquantstats import Portfolio
from jquantstats.exceptions import InfinitePositionError, UnpricedAssetError

DATES = [date(2024, 1, 1) + timedelta(days=i) for i in range(5)]
GOOD = [100.0, 110.0, 121.0, 133.1, 146.41]


def _portfolio(prices: list[float | None], positions: list[float | None] | None = None) -> Portfolio:
    """Return a portfolio with the asset A, and an asset B without problems."""
    positions = [1000.0] * 5 if positions is None else positions
    return Portfolio.from_cash_position(
        prices=pl.DataFrame({"date": DATES, "A": pl.Series(prices, dtype=pl.Float64), "B": GOOD}),
        cash_position=pl.DataFrame({"date": DATES, "A": pl.Series(positions, dtype=pl.Float64), "B": [0.0] * 5}),
        aum=1e4,
    )


def _nav(portfolio: Portfolio) -> float:
    """Return the final NAV."""
    return portfolio.nav_accumulated["NAV_accumulated"][-1]


@pytest.mark.parametrize("bad", [None, math.nan, 0.0, math.inf])
def test_unusable_price_raises(bad: float | None) -> None:
    """The error names the asset and the date."""
    portfolio = _portfolio([*GOOD[:2], bad, *GOOD[3:]])
    for request in (lambda: portfolio.profit, lambda: portfolio.stats, lambda: portfolio.report.to_html()):
        with pytest.raises(UnpricedAssetError, match=r"'A' has .* at 2024-01-03") as caught:
            request()
    assert caught.value.asset == "A"
    assert caught.value.when == DATES[2]
    assert caught.value.price == (None if bad is None or math.isnan(bad) else bad)


def test_error_without_dates_names_the_row() -> None:
    """Without dates the row number is shown."""
    prices = pl.DataFrame({"A": [100.0, None, 120.0]})
    portfolio = Portfolio(prices=prices, cashposition=pl.DataFrame({"A": [1000.0] * 3}), aum=1e4)
    with pytest.raises(UnpricedAssetError, match="has no price at row 1,"):
        _ = portfolio.profits


@pytest.mark.parametrize("bad", [None, math.nan, 0.0, math.inf])
def test_units_do_not_hide_the_price(bad: float | None) -> None:
    """from_position multiplies by the bad price, which must not hide it."""
    prices = pl.DataFrame({"A": [100.0, bad, 120.0]})
    portfolio = Portfolio.from_position(prices=prices, position=pl.DataFrame({"A": [10.0] * 3}), aum=1e4)
    with pytest.raises(UnpricedAssetError):
        _ = portfolio.profits


def test_dropping_the_date_gives_the_right_nav() -> None:
    """The fix that the error suggests keeps the profit across the gap."""
    prices = pl.DataFrame({"A": [100.0, None, 120.0]})
    keep = prices["A"].is_not_null()
    units = pl.DataFrame({"A": [10.0] * 3})
    portfolio = Portfolio.from_position(prices=prices.filter(keep), position=units.filter(keep), aum=1e4)
    assert _nav(portfolio) == pytest.approx(10_200.0)


def test_prices_may_start_late_and_end_early() -> None:
    """An asset that starts or stops trading is not a gap."""
    assert _nav(_portfolio([None, 110.0, 121.0, 133.1, None])) == pytest.approx(10_200.0)


@pytest.mark.parametrize("positions", [[0.0] * 5, [None] * 5, [math.nan] * 5])
def test_asset_that_is_never_held_needs_no_prices(positions: list[float | None]) -> None:
    """Without a position the prices do not matter."""
    assert _nav(_portfolio([100.0, None, 0.0, math.inf, 100.0], positions)) == 1e4


def test_held_asset_without_any_price() -> None:
    """An asset that does not trade in the whole period has no profit."""
    assert _nav(_portfolio([None] * 5)) == 1e4


def test_missing_positions_count_as_zero() -> None:
    """Missing positions, as in the warm-up of a volatility, are still accepted."""
    assert _nav(_portfolio(GOOD, [None, math.nan, 1000.0, 1000.0, 1000.0])) == pytest.approx(10_200.0)


def test_negative_prices_are_accepted() -> None:
    """Some futures have negative prices."""
    assert math.isfinite(_nav(_portfolio([10.0, 5.0, -5.0, -10.0, 5.0])))


@pytest.mark.parametrize("position", [math.inf, -math.inf])
def test_infinite_position_raises(position: float) -> None:
    """An infinite position is not counted as zero."""
    with pytest.raises(InfinitePositionError, match="'A' is infinite at 2024-01-02") as caught:
        _ = _portfolio(GOOD, [1000.0, position, 1000.0, 1000.0, 1000.0]).profit
    assert (caught.value.asset, caught.value.when) == ("A", DATES[1])


def test_from_weights_does_not_report_a_wrong_nav() -> None:
    """The simulation accepts the gap, but the P&L across it is unknown."""
    prices = pl.DataFrame({"A": [100.0, None, 120.0]})
    portfolio = Portfolio.from_weights(prices=prices, weights=pl.DataFrame({"A": [1.0, None, None]}), aum=1000.0)
    with pytest.raises(UnpricedAssetError):
        _ = portfolio.nav_accumulated
