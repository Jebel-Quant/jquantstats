"""from_weights ignores the weight of an asset on a row without a price."""

from __future__ import annotations

import math

import polars as pl
import polars.testing as pt
import pytest

from jquantstats import Portfolio
from jquantstats.exceptions import UnpricedAssetError


def _frame(a: list[float | None], b: list[float | None]) -> pl.DataFrame:
    """Return a frame with the assets A and B."""
    return pl.DataFrame({"A": a, "B": b}, schema={"A": pl.Float64, "B": pl.Float64})


B = [50.0, 50.0, 40.0, 50.0, 60.0]
ENDS = _frame([100.0, 120.0, None, None, None], B)
LATE = _frame([None, None, 100.0, 110.0, 120.0], B)


@pytest.mark.parametrize("missing", [None, math.nan])
def test_the_share_of_an_unpriced_asset_stays_in_cash(missing: float | None) -> None:
    """The weight counts as empty, and the other assets keep theirs."""
    prices = LATE.with_columns(A=pl.Series([missing, missing, 100.0, 110.0, 120.0]))
    weights = _frame([0.5, None, None, None, None], [0.5, None, None, None, None])
    portfolio = Portfolio.from_weights(prices, weights, aum=1000.0)
    empty = Portfolio.from_weights(prices, weights.with_columns(A=pl.lit(None, pl.Float64)), aum=1000.0)
    pt.assert_frame_equal(portfolio.nav_accumulated, empty.nav_accumulated)
    assert portfolio.units["A"].fill_nan(None).to_list() == [None, None, 0.0, 0.0, 0.0]
    assert portfolio.units["B"].to_list() == [10.0] * 5


def test_the_asset_is_bought_at_the_next_rebalancing_with_a_price() -> None:
    """The weight is not applied late, only when it is given again."""
    weights = _frame([0.5, None, None, 0.5, None], [0.5, None, None, 0.5, None])
    units = Portfolio.from_weights(LATE, weights, aum=1000.0).units["A"]
    assert units.to_list() == pytest.approx([None, None, 0.0, 500 / 110, 500 / 110])


@pytest.mark.parametrize("target", [0.5, 0.0, None])
@pytest.mark.parametrize("cost_bps", [0.0, 20.0])
def test_an_asset_that_ended_is_not_traded(target: float | None, cost_bps: float) -> None:
    """It keeps its last value, which is part of the NAV that sizes the other trades."""
    weights = _frame([0.5, None, None, target, None], [0.5, None, None, 0.5, None])
    portfolio = Portfolio.from_weights(ENDS, weights, aum=1000.0, cost_bps=cost_bps)
    assert portfolio.units["A"].is_null().to_list() == [False, False, True, True, True]

    nav = portfolio.nav_accumulated["NAV_accumulated"]
    paid = portfolio.realized_costs
    assert portfolio.units["B"][3] * B[3] == pytest.approx(0.5 * (nav[3] + paid["B"][3]))
    assert paid["A"].to_list()[1:] == [0.0] * 4
    if cost_bps == 0.0:
        assert nav.to_list() == pytest.approx([1000.0, 1100.0, 1000.0, 1100.0, 1210.0])


@pytest.mark.parametrize("target", [0.5, 0.0, None])
def test_units_are_carried_forward_until_the_price_returns(target: float | None) -> None:
    """A rebalancing in the gap changes the other asset only."""
    prices = _frame([100.0, 120.0, None, 110.0, 130.0], B)
    weights = _frame([0.5, None, target, None, 0.5], [0.5, None, 0.25, None, 0.5])
    units = Portfolio.from_weights(prices, weights, aum=1000.0).units
    # On the third day A is worth 5 x 120 and B 10 x 40, so a quarter of 1000 buys 6.25 units of B.
    assert units["A"].to_list()[:4] == [5.0, 5.0, None, 5.0]
    assert units["B"].to_list()[:4] == pytest.approx([10.0, 10.0, 6.25, 6.25])
    assert units["A"][4] * 130.0 == pytest.approx(units["B"][4] * 60.0)


def test_a_row_without_any_priced_weight_still_rebalances() -> None:
    """The other assets are sold, as their weight in that row is empty."""
    weights = _frame([None, None, None, 1.0, None], [1.0, None, None, None, None])
    portfolio = Portfolio.from_weights(ENDS, weights, aum=1000.0)
    assert portfolio.units["B"].to_list() == [20.0, 20.0, 20.0, 0.0, 0.0]


def test_a_gap_while_holding_still_raises() -> None:
    """The profit across a gap that is not filled stays undefined."""
    prices = _frame([100.0, None, 110.0, 120.0, 130.0], B)
    weights = _frame([0.5, 0.5, None, None, None], [0.5, 0.5, None, None, None])
    with pytest.raises(UnpricedAssetError):
        _ = Portfolio.from_weights(prices, weights, aum=1000.0).profit
    assert Portfolio.from_weights(prices, weights, aum=1000.0, max_gap=1).units["A"][1] == 5.0
