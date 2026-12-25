"""Costs and turnover count the actual trades (issue #1156)."""

from __future__ import annotations

import math

import polars as pl
import pytest

from jquantstats import Portfolio

FLAT = [100.0] * 5


def _portfolio(prices: list[float | None], units: list[float | None], dated: bool = False) -> Portfolio:
    """Return a portfolio of one asset with a unit cost and an aum of 1000."""
    dates = {"date": pl.date_range(pl.date(2024, 1, 1), pl.date(2024, 1, len(prices)), eager=True)} if dated else {}
    return Portfolio.from_position(
        prices=pl.DataFrame({**dates, "A": pl.Series(prices, dtype=pl.Float64)}),
        position=pl.DataFrame({**dates, "A": pl.Series(units, dtype=pl.Float64)}),
        aum=1000.0,
        cost_per_unit=0.01,
    )


def _traded(portfolio: Portfolio) -> list[float]:
    """Return the traded value per row, which costs and turnover have to agree on."""
    units = portfolio.position_delta_costs["cost"] / 0.01
    traded = (units * portfolio.prices["A"].abs()).fill_null(0.0).to_list()
    assert (portfolio.turnover["turnover"] * 1000.0).to_list() == pytest.approx(traded)
    return traded


@pytest.mark.parametrize("empty", [0.0, None, math.nan])
def test_empty_cash_positions_are_zero(empty: float | None) -> None:
    """Every entry and exit is a trade."""
    portfolio = Portfolio.from_cash_position(
        prices=pl.DataFrame({"A": FLAT}),
        cash_position=pl.DataFrame({"A": pl.Series([empty, 500.0, 500.0, empty, 500.0], dtype=pl.Float64)}),
        aum=1000.0,
        cost_per_unit=0.01,
    )
    assert _traded(portfolio) == pytest.approx([0, 500, 0, 500, 500])


def test_empty_units_are_not_a_trade() -> None:
    """They carry the last units forward, so only the zero is a sale."""
    assert _traded(_portfolio(FLAT, [None, 5.0, None, 0.0, None])) == pytest.approx([0, 500, 0, 500, 0])


@pytest.mark.parametrize("dated", [True, False])
def test_price_moves_are_not_trades(dated: bool) -> None:
    """Holding the same units costs nothing."""
    portfolio = _portfolio([100.0, 110.0, 90.0, 120.0], [5.0] * 4, dated)
    assert _traded(portfolio) == pytest.approx([0, 0, 0, 0], abs=1e-9)
    assert portfolio.position_delta_costs.columns == (["date", "cost"] if dated else ["cost"])


def test_trades_are_valued_at_the_price_of_the_day() -> None:
    """Two units at 110 are bought, and four at 90 are sold."""
    assert _traded(_portfolio([100.0, 110.0, 90.0], [5.0, 7.0, 3.0])) == pytest.approx([0, 220, 360])


def test_price_gap_is_not_a_round_trip() -> None:
    """The units are carried across days without a price."""
    assert _traded(_portfolio([100.0, None, None, 120.0], [5.0, None, None, 5.0])) == pytest.approx([0, 0, 0, 0])
    assert _traded(_portfolio([100.0, None, None, 120.0], [5.0, None, None, 7.0])) == pytest.approx([0, 0, 0, 240])


def test_sale_in_a_gap_is_charged_when_the_price_returns() -> None:
    """Without a price the sale cannot be valued earlier."""
    assert _traded(_portfolio([100.0, None, 120.0], [5.0, 0.0, 0.0])) == pytest.approx([0, 0, 600])


def test_asset_that_stops_trading_is_not_sold() -> None:
    """Without a price there is no trade, unless the position is closed before."""
    assert _traded(_portfolio([100.0, 100.0, None, None], [5.0, 5.0, None, None])) == pytest.approx([0, 0, 0, 0])
    assert _traded(_portfolio([100.0, 100.0, None, None], [5.0, 0.0, None, None])) == pytest.approx([0, 500, 0, 0])


def test_asset_that_starts_later() -> None:
    """The first purchase is charged."""
    assert _traded(_portfolio([None, 100.0, 100.0], [None, 5.0, 5.0])) == pytest.approx([0, 500, 0])


def test_negative_prices() -> None:
    """A trade at a negative price still costs money."""
    assert _traded(_portfolio([10.0, -10.0, -20.0], [1.0, 2.0, 4.0])) == pytest.approx([0, 10, 40])


@pytest.mark.parametrize("price", [1.0, 100.0, 5000.0, -20.0])
def test_cost_per_unit_does_not_depend_on_the_price(price: float) -> None:
    """Ten shares at 0.01 cost 0.10 (issue #1165)."""
    portfolio = _portfolio([price] * 3, [0.0, 10.0, 0.0])
    assert portfolio.position_delta_costs["cost"].to_list() == pytest.approx([0.0, 0.1, 0.1])
    assert portfolio.net_cost_nav["NAV_accumulated_net"].to_list() == pytest.approx([1000.0, 999.9, 999.8])


def test_turnover_bps_replaces_a_cost_on_the_traded_value() -> None:
    """Charging 100 bps equals the former cost of 0.01 per unit of traded value."""
    portfolio = _portfolio([100.0, 110.0, 90.0], [5.0, 7.0, 3.0])
    cost = portfolio.returns["returns"] - portfolio.cost_adjusted_returns(100.0)["returns"]
    assert (cost * 1000.0).to_list() == pytest.approx([0.0, 2.2, 3.6])


def test_whole_numbers() -> None:
    """Integer columns work too."""
    frame = pl.DataFrame({"A": [100, 100, 100]})
    portfolio = Portfolio(prices=frame, cashposition=pl.DataFrame({"A": [0, 500, 0]}), aum=1000.0, cost_per_unit=0.01)
    assert _traded(portfolio) == pytest.approx([0, 500, 500])


def test_first_trade_after_the_warm_up_is_charged() -> None:
    """The volatility needs some rows, so from_risk_position starts later."""
    prices = pl.DataFrame({"A": [100.0, 101.0, 99.0, 102.0, 101.0, 103.0]})
    risk = pl.DataFrame({"A": [1.0] * 6})
    portfolio = Portfolio.from_risk_position(prices, risk, aum=1000.0, vola=3, cost_per_unit=0.01)
    first = portfolio.cashposition["A"].is_not_null().arg_true()[0]
    assert first > 0
    assert _traded(portfolio)[first] == pytest.approx(portfolio.cashposition["A"][first])
