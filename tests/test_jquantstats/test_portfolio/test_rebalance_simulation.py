"""Tests for `simulate_rebalancing`, the segment-wise simulation behind `from_weights`.

The simulation loops over rebalancing rows only and fills the rows between them
in bulk. `_row_by_row` is the plain one-row-per-iteration recursion it replaced;
the two must agree exactly, whatever the rebalancing pattern.
"""

from __future__ import annotations

import numpy as np
import pytest

from jquantstats._rebalance import RebalancingPath, simulate_rebalancing

_ROWS = 60
_ASSETS = ["A", "B", "C", "D"]


def _row_by_row(
    prices: np.ndarray, weights: np.ndarray, is_rebalancing: np.ndarray, aum: float, cost_bps: float, compounding: bool
) -> RebalancingPath:
    """Simulate the book one row at a time (the original implementation).

    Args:
        prices: Price matrix, shape ``(t, n)``.
        weights: Target weights, shape ``(t, n)``. NaN keeps the units.
        is_rebalancing: Rebalancing flag per row.
        aum: Starting capital.
        cost_bps: One-way cost in basis points.
        compounding: Size trades off the current nav when True, off *aum* otherwise.

    Returns:
        RebalancingPath: Units, costs, cash and nav per row.
    """
    n_rows, n_assets = prices.shape
    units, costs = np.zeros((n_rows, n_assets)), np.zeros((n_rows, n_assets))
    cash, nav = np.zeros(n_rows), np.zeros(n_rows)
    held, balance = np.zeros(n_assets), aum
    for t in range(n_rows):
        price = prices[t]
        if is_rebalancing[t]:
            kept = np.isnan(weights[t])
            involved = ~kept & ((weights[t] != 0.0) | (held != 0.0))
            base = balance + np.nansum(held * price) if compounding else aum
            bought = ~kept & (weights[t] != 0.0)
            target = np.divide(base * weights[t], price, out=np.where(kept, held, 0.0), where=bought)
            traded = np.multiply(target - held, price, out=np.zeros(n_assets), where=involved)
            costs[t] = cost_bps / 10_000 * np.abs(traded)
            balance -= traded.sum() + costs[t].sum()
            held = target
        units[t], cash[t], nav[t] = held, balance, balance + np.nansum(held * price)
    return RebalancingPath(units=units, costs=costs, cash=cash, nav=nav)


@pytest.fixture
def market() -> tuple[np.ndarray, np.ndarray]:
    """Prices with holes, and random target weights, of which some are empty."""
    rng = np.random.default_rng(7)
    prices = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (_ROWS, len(_ASSETS))), axis=0))
    prices[_HOLES, 1] = np.nan
    weights = rng.normal(0.25, 0.3, (_ROWS, len(_ASSETS)))
    weights[:, 3] = np.where(rng.random(_ROWS) < 0.5, 0.0, weights[:, 3])  # asset D enters and exits
    weights[rng.random(_ROWS) < 0.3, 2] = np.nan  # an empty weight keeps the units of asset C
    weights[_HOLES, 1] = np.nan  # without a price there is no trade
    return prices, weights


_HOLES = [3, 4, 17]

_PATTERNS = {
    "never": np.zeros(_ROWS, dtype=bool),
    "every row": np.ones(_ROWS, dtype=bool),
    "first and last": np.isin(np.arange(_ROWS), [0, _ROWS - 1]),
    "late start": np.isin(np.arange(_ROWS), [10, 25, 40]),
    "irregular": np.isin(np.arange(_ROWS), [0, 1, 2, 9, 30, 31, 58]),
}


@pytest.mark.parametrize("pattern", _PATTERNS.values(), ids=_PATTERNS.keys())
@pytest.mark.parametrize(("cost_bps", "compounding"), [(0.0, True), (12.5, True), (12.5, False)])
def test_matches_row_by_row(market, pattern, cost_bps, compounding) -> None:
    """Every field equals the row-by-row recursion exactly."""
    prices, weights = market
    got = simulate_rebalancing(prices, weights, pattern, 1e6, _ASSETS, cost_bps=cost_bps, compounding=compounding)
    want = _row_by_row(prices, weights, pattern, 1e6, cost_bps, compounding)
    for field in RebalancingPath._fields:
        np.testing.assert_array_equal(getattr(got, field), getattr(want, field), err_msg=field)


def test_never_rebalancing_holds_cash(market) -> None:
    """Without a rebalancing row the book is all cash at the starting capital."""
    prices, weights = market
    path = simulate_rebalancing(prices, weights, _PATTERNS["never"], 5e5, _ASSETS)
    assert not path.units.any()
    np.testing.assert_array_equal(path.cash, 5e5)
    np.testing.assert_array_equal(path.nav, 5e5)
