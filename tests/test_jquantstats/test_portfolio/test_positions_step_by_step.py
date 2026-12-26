"""The example of the notebook positions_step_by_step.py, with 3 assets over 10 days.

A has a price on every day, B starts on day 3, and C is delisted after day 7. Units
or weights are given on days 1, 4 and 8 only. All expected numbers are worked out by
hand.
"""

from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from jquantstats import Portfolio

ASSETS = ["A", "B", "C"]
DAYS = [date(2024, 1, day) for day in range(1, 11)]
TRADING_DAYS = [DAYS[0], DAYS[3], DAYS[7]]
PRICES = pl.DataFrame(
    {
        "date": DAYS,
        "A": [100.0, 100.0, 110.0, 110.0, 110.0, 120.0, 120.0, 120.0, 130.0, 130.0],
        "B": [None, None, 50.0, 50.0, 55.0, 55.0, 60.0, 60.0, 60.0, 66.0],
        "C": [20.0, 20.0, 20.0, 25.0, 25.0, 25.0, 20.0, None, None, None],
    }
)


def _assert_frame(actual: pl.DataFrame, expected: dict[str, list[float | None]]) -> None:
    """Compare every asset on every day, including the empty values."""
    assert actual["date"].to_list() == DAYS
    for asset in ASSETS:
        assert actual[asset].to_list() == pytest.approx(expected[asset]), asset


def _divide(values: dict[str, list[float | None]], nav: tuple[float, ...]) -> dict[str, list[float | None]]:
    """Turn the values of the positions into weights."""
    return {
        asset: [None if value is None else value / total for value, total in zip(column, nav, strict=True)]
        for asset, column in values.items()
    }


class TestUnits:
    """An empty value keeps the units, and a zero sells them."""

    UNITS = pl.DataFrame({"date": TRADING_DAYS, "A": [5.0, None, 2.0], "B": [4.0, 6.0, 0.0], "C": [10.0, 20.0, 20.0]})
    PORTFOLIO = Portfolio.from_position(prices=PRICES, position=UNITS, aum=1000.0)
    NAV = (1000.0, 1000.0, 1050.0, 1100.0, 1130.0, 1180.0, 1110.0, 1110.0, 1130.0, 1130.0)

    def test_units(self) -> None:
        """They are carried forward, and empty on days without a price."""
        expected = {
            "A": [5.0] * 7 + [2.0] * 3,
            "B": [None, None, 4.0, 6.0, 6.0, 6.0, 6.0, 0.0, 0.0, 0.0],
            "C": [10.0, 10.0, 10.0, 20.0, 20.0, 20.0, 20.0, None, None, None],
        }
        _assert_frame(self.PORTFOLIO.units, expected)

    def test_cash_positions(self) -> None:
        """They are units times price."""
        expected = {
            "A": [500.0, 500.0, 550.0, 550.0, 550.0, 600.0, 600.0, 240.0, 260.0, 260.0],
            "B": [None, None, 200.0, 300.0, 330.0, 330.0, 360.0, 0.0, 0.0, 0.0],
            "C": [200.0, 200.0, 200.0, 500.0, 500.0, 500.0, 400.0, None, None, None],
        }
        _assert_frame(self.PORTFOLIO.cashposition, expected)

    def test_profit_and_nav(self) -> None:
        """The profit is the units of the day before times the change in price."""
        nav = self.PORTFOLIO.nav_accumulated
        profit = [0.0, 0.0, 5 * 10.0, 10 * 5.0, 6 * 5.0, 5 * 10.0, 6 * 5.0 - 20 * 5.0, 0.0, 2 * 10.0, 0.0]
        assert nav["profit"].to_list() == pytest.approx(profit)
        assert nav["NAV_accumulated"].to_list() == pytest.approx(self.NAV)

    def test_weights(self) -> None:
        """They follow from the units on every day."""
        values = {
            "A": [500.0, 500.0, 550.0, 550.0, 550.0, 600.0, 600.0, 240.0, 260.0, 260.0],
            "B": [None, None, 200.0, 300.0, 330.0, 330.0, 360.0, 0.0, 0.0, 0.0],
            "C": [200.0, 200.0, 200.0, 500.0, 500.0, 500.0, 400.0, None, None, None],
        }
        _assert_frame(self.PORTFOLIO.weights, _divide(values, self.NAV))


class TestWeights:
    """Weights are turned into units on the trading days, and computed from the units on all others."""

    WEIGHTS = pl.DataFrame({"date": TRADING_DAYS, "A": [0.5, None, 0.4], "B": [0.3, 0.3, 0.4], "C": [0.2, 0.2, 0.2]})
    PORTFOLIO = Portfolio.from_weights(prices=PRICES, weights=WEIGHTS, aum=1000.0)
    # Day 4: 1100 x 0.3 / 50 of B and 1100 x 0.2 / 25 of C. Day 8: 1172 x 0.4 / price of A and B.
    A_LAST, B_LAST = 468.8 / 120, 468.8 / 60
    NAV_9 = 1172.0 + A_LAST * 10
    NAV = (1000.0, 1000.0, 1050.0, 1100.0, 1133.0, 1183.0, 1172.0, 1172.0, NAV_9, NAV_9 + B_LAST * 6)

    def test_units(self) -> None:
        """B is bought on day 4, not on day 3, as its first weight had no price."""
        expected = {
            "A": [5.0] * 7 + [self.A_LAST] * 3,
            "B": [None, None, 0.0, 6.6, 6.6, 6.6, 6.6] + [self.B_LAST] * 3,
            "C": [10.0, 10.0, 10.0, 8.8, 8.8, 8.8, 8.8, None, None, None],
        }
        _assert_frame(self.PORTFOLIO.units, expected)

    def test_nav(self) -> None:
        """The last value of C stays in the NAV."""
        assert self.PORTFOLIO.nav_accumulated["NAV_accumulated"].to_list() == pytest.approx(self.NAV)

    def test_weights(self) -> None:
        """The given weights hold on the trading days, and drift in between."""
        a, b = self.A_LAST, self.B_LAST
        values = {
            "A": [500.0, 500.0, 550.0, 550.0, 550.0, 600.0, 600.0, 468.8, a * 130, a * 130],
            "B": [None, None, 0.0, 330.0, 363.0, 363.0, 396.0, 468.8, b * 60, b * 66],
            "C": [200.0, 200.0, 200.0, 220.0, 220.0, 220.0, 176.0, None, None, None],
        }
        expected = _divide(values, self.NAV)
        assert [expected[asset][3] for asset in ASSETS] == pytest.approx([0.5, 0.3, 0.2])
        assert [expected[asset][7] for asset in ASSETS[:2]] == pytest.approx([0.4, 0.4])
        _assert_frame(self.PORTFOLIO.weights, expected)
