"""The capital of a portfolio is a finite, positive number (issue #1137)."""

from __future__ import annotations

import math

import polars as pl
import pytest

from jquantstats import Portfolio
from jquantstats.exceptions import NonPositiveAumError

PRICES = pl.DataFrame({"A": [100.0, 110.0, 121.0]})
POSITIONS = pl.DataFrame({"A": [1000.0, 1000.0, 1000.0]})


@pytest.mark.parametrize("aum", [math.nan, math.inf, -math.inf, 0.0, -1.0])
def test_rejects_unusable_capital(aum: float) -> None:
    """Every way to build a portfolio rejects a capital that gives no usable NAV."""
    for build in (
        lambda: Portfolio(prices=PRICES, cashposition=POSITIONS, aum=aum),
        lambda: Portfolio.from_cash_position(prices=PRICES, cash_position=POSITIONS, aum=aum),
        lambda: Portfolio.from_position(prices=PRICES, position=POSITIONS, aum=aum),
        lambda: Portfolio.from_weights(prices=PRICES, weights=pl.DataFrame({"A": [1.0, None, None]}), aum=aum),
    ):
        with pytest.raises(NonPositiveAumError, match="strictly positive and finite"):
            build()
