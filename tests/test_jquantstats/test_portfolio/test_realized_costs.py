"""Realized costs must belong to an asset and be real costs."""

from __future__ import annotations

import math

import polars as pl
import pytest

from jquantstats import Portfolio
from jquantstats.exceptions import AssetMismatchError

PRICES = pl.DataFrame({"A": [100.0, 110.0, 121.0], "B": [10.0, 10.0, 10.0]})
CASH = pl.DataFrame({"A": [1000.0] * 3, "B": [100.0] * 3})


def _portfolio(costs: pl.DataFrame) -> Portfolio:
    """The same positions with different costs."""
    return Portfolio.from_cash_position(PRICES, CASH, aum=1e4, realized_costs=costs)


def test_costs_of_an_unknown_asset_raise() -> None:
    """They were ignored before, which made the NAV too high."""
    with pytest.raises(AssetMismatchError, match=r"^realized_costs .* prices has no numeric column for \['Z'\]"):
        _portfolio(pl.DataFrame({"A": [1.0] * 3, "Z": [1.0] * 3}))


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (-1.0, r"^realized_costs of 'B' must be non-negative, got -1\.0$"),
        (math.nan, r"^realized_costs of 'B' must be finite, got nan$"),
        (math.inf, r"^realized_costs of 'B' must be finite, got inf$"),
    ],
)
def test_invalid_costs_raise(value: float, message: str) -> None:
    """The error names the asset, and comes with the construction."""
    with pytest.raises(ValueError, match=message):
        _portfolio(pl.DataFrame({"A": [1.0] * 3, "B": [0.0, value, 0.0]}))


def test_empty_and_whole_number_costs_are_accepted() -> None:
    """An empty value is no cost."""
    portfolio = _portfolio(pl.DataFrame({"A": [1, None, 2]}))
    assert portfolio.profit["profit"].to_list() == pytest.approx([-1.0, 100.0, 98.0])


def test_infinite_price_is_reported_as_such_by_from_weights() -> None:
    """The simulation must not blame its own costs for the price."""
    prices = pl.DataFrame({"A": [100.0, math.inf, 100.0, 100.0]})
    weights = pl.DataFrame({"A": [0.5, None, 0.4, None]})
    with pytest.raises(ValueError, match="price"):
        _ = Portfolio.from_weights(prices, weights, aum=1e4, cost_bps=5.0).nav_accumulated
