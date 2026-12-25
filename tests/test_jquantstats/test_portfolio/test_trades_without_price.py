"""Nothing is traded on a day without a price, so units and turnover agree."""

from __future__ import annotations

import math

import polars as pl
import pytest

from jquantstats import Portfolio

AUM = 1000.0


def _portfolio(prices: list[float | None], units: list[float | None], missing: float | None) -> Portfolio:
    """A portfolio of one asset, whose missing prices are null or NaN."""
    values = [missing if price is None else price for price in prices]
    return Portfolio.from_position(
        pl.DataFrame({"A": pl.Series(values, dtype=pl.Float64)}),
        pl.DataFrame({"A": pl.Series(units, dtype=pl.Float64)}),
        aum=AUM,
    )


@pytest.mark.parametrize("missing", [None, math.nan])
@pytest.mark.parametrize(
    ("prices", "units", "traded"),
    [
        pytest.param([20.0, 25.0, None, None], [10.0] * 4, [10.0, 0.0, 0.0, 0.0], id="delisting"),
        pytest.param([20.0, None, 25.0, 25.0], [5.0] * 4, [5.0, 0.0, 0.0, 0.0], id="gap"),
        pytest.param([20.0, None, 25.0, 25.0], [5.0, 5.0, 8.0, 0.0], [5.0, 0.0, 3.0, -8.0], id="trade after a gap"),
        pytest.param([None, None, 25.0, 25.0], [4.0] * 4, [0.0, 0.0, 4.0, 0.0], id="late start"),
    ],
)
def test_trades(
    prices: list[float | None], units: list[float | None], traded: list[float], missing: float | None
) -> None:
    """Only real changes of the units are trades, and turnover sees the same ones."""
    portfolio = _portfolio(prices, units, missing)
    currency = [n * (price or 0.0) for n, price in zip(traded, prices, strict=True)]
    assert portfolio.trades_units["A"].to_list() == pytest.approx(traded)
    assert portfolio.trades_currency["A"].to_list() == pytest.approx(currency)
    assert portfolio.turnover["turnover"].to_list()[1:] == pytest.approx([abs(value) / AUM for value in currency[1:]])


def test_agrees_with_turnover_of_a_compounding_portfolio() -> None:
    """There the turnover is measured against the NAV of the day before."""
    prices = pl.DataFrame({"A": [None, 100.0, 110.0, 105.0, 120.0], "B": [50.0, 52.0, 51.0, None, None]})
    weights = pl.DataFrame({"A": [0.5, 0.5, None, 0.2, 0.7], "B": [0.4, 0.3, 0.6, 0.1, None]})
    portfolio = Portfolio.from_weights(prices, weights, aum=AUM)
    capital = portfolio.nav_accumulated["NAV_accumulated"].shift(1)
    expected = portfolio.trades_currency.select(pl.sum_horizontal(pl.all().abs())).to_series() / capital
    assert portfolio.turnover["turnover"].to_list()[1:] == pytest.approx(expected.to_list()[1:])


def test_an_infinite_price_without_a_trade_is_no_trade() -> None:
    """Zero units times an infinite price must not become NaN."""
    portfolio = Portfolio.from_cash_position(
        pl.DataFrame({"A": [100.0, math.inf, 100.0]}), pl.DataFrame({"A": [0.0] * 3}), aum=AUM
    )
    assert portfolio.trades_currency["A"].to_list() == [0.0] * 3
