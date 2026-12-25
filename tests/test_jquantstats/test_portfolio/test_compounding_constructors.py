"""Every constructor can measure returns against the current NAV (issue #1208)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import polars as pl
import polars.testing as pt
import pytest

from jquantstats import Portfolio

AUM = 1000.0
PRICES = pl.DataFrame(
    100.0 * np.cumprod(1.0 + np.random.default_rng(6).normal(0.0, 0.01, (40, 2)), axis=0), schema=["A", "B"]
)
HELD = pl.DataFrame({"A": [3.0] * 40, "B": [2.0] * 20 + [4.0] * 20})

BUILDERS: dict[str, Callable[..., Portfolio]] = {
    "position": lambda **kwargs: Portfolio.from_position(PRICES, HELD, aum=AUM, **kwargs),
    "risk": lambda **kwargs: Portfolio.from_risk_position(PRICES, HELD, aum=AUM, vola=5, **kwargs),
}


@pytest.mark.parametrize("build", BUILDERS.values(), ids=BUILDERS.keys())
def test_same_as_the_cash_positions(build: Callable[..., Portfolio]) -> None:
    """Results are those of ``from_cash_position``, with and without compounding."""
    default = build()
    assert not default.compounding
    for compounding in (False, True):
        portfolio = build(compounding=compounding)
        expected = Portfolio.from_cash_position(PRICES, default.cashposition, aum=AUM, compounding=compounding)
        for frame in ("cashposition", "nav_accumulated", "returns", "turnover"):
            pt.assert_frame_equal(getattr(portfolio, frame), getattr(expected, frame))
    pt.assert_frame_equal(default.returns, build(compounding=False).returns)


def test_units_held_give_the_growth_of_the_nav() -> None:
    """The NAV triples, which is a gain of 200%."""
    prices = pl.DataFrame({"A": [100.0, 200.0, 300.0]})
    portfolio = Portfolio.from_position(prices, pl.DataFrame({"A": [10.0] * 3}), aum=AUM, compounding=True)
    assert portfolio.nav_accumulated["NAV_accumulated"].to_list() == [1000.0, 2000.0, 3000.0]
    assert portfolio.returns["returns"].to_list() == [0.0, 1.0, 0.5]
    assert portfolio.stats.comp()["returns"] == pytest.approx(2.0)
