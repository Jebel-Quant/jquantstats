"""``smoothed_holding`` averages the units, so that it does not create trades of its own."""

from __future__ import annotations

import math

import polars as pl
import polars.testing as pt
import pytest

from jquantstats import Portfolio
from jquantstats.exceptions import UnpricedAssetError

PRICES = pl.DataFrame({"A": [100.0, 110.0, 121.0, 110.0, 100.0, 120.0], "B": [None, 50.0, 55.0, 50.0, None, None]})


def _portfolio(units: dict[str, list[float]]) -> Portfolio:
    """Hold *units* of the two assets, of which B starts late and is delisted."""
    return Portfolio.from_position(PRICES, pl.DataFrame(units), aum=1000.0, cost_per_unit=1.0)


@pytest.mark.parametrize("n", [1, 2, 10])
def test_a_portfolio_that_never_trades_is_unchanged(n: int) -> None:
    """Units, NAV, costs and turnover stay the same."""
    held = _portfolio({"A": [5.0] * 6, "B": [4.0] * 6})
    smoothed = held.smoothed_holding(n)
    for frame in ("units", "nav_accumulated", "position_delta_costs", "turnover"):
        pt.assert_frame_equal(getattr(smoothed, frame), getattr(held, frame))


def test_an_exit_is_spread_over_the_window() -> None:
    """Six units are sold in three steps of two, whatever the price does."""
    smoothed = _portfolio({"A": [6.0, 6.0, 6.0, 0.0, 0.0, 0.0], "B": [0.0] * 6}).smoothed_holding(2)
    assert smoothed.units["A"].to_list() == pytest.approx([6.0, 6.0, 6.0, 4.0, 2.0, 0.0])
    assert smoothed.position_delta_costs["cost"].to_list() == pytest.approx([0.0, 0.0, 0.0, 2.0, 2.0, 2.0])


@pytest.mark.parametrize("price", [0.0, math.inf])
def test_an_unusable_price_is_still_reported(price: float) -> None:
    """Averaging does not hide the price behind a position of zero."""
    prices = pl.DataFrame({"A": [100.0, price, 100.0]})
    portfolio = Portfolio.from_cash_position(prices, pl.DataFrame({"A": [500.0, 0.0, 0.0]}), aum=1000.0)
    with pytest.raises(UnpricedAssetError):
        _ = portfolio.smoothed_holding(1).profit
