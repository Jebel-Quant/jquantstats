"""Costs, vol_cap and aum are checked before they are used (issue #1146)."""

from __future__ import annotations

import math
import warnings

import polars as pl
import pytest

from jquantstats import CostModel, Portfolio
from jquantstats.exceptions import NonPositiveAumError

PRICES = pl.DataFrame({"A": [100.0, 110.0, 105.0, 120.0, 118.0]})
POSITIONS = pl.DataFrame({"A": [1000.0, 2000.0, 1000.0, 2000.0, 1000.0]})
BAD_COSTS = [(-1.0, "non-negative"), (math.nan, "finite"), (math.inf, "finite")]


@pytest.mark.parametrize(("cost", "problem"), BAD_COSTS)
def test_portfolio_rejects_bad_cost_per_unit(cost: float, problem: str) -> None:
    """A negative cost would add profit, and NaN or infinity would spoil the NAV."""
    for build in (
        lambda: Portfolio(prices=PRICES, cashposition=POSITIONS, aum=1e4, cost_per_unit=cost),
        lambda: Portfolio.from_cash_position(prices=PRICES, cash_position=POSITIONS, aum=1e4, cost_per_unit=cost),
        lambda: Portfolio.from_position(prices=PRICES, position=POSITIONS, aum=1e4, cost_per_unit=cost),
        lambda: Portfolio.from_risk_position(
            prices=PRICES, risk_position=POSITIONS, aum=1e4, vola=2, cost_per_unit=cost
        ),
    ):
        with pytest.raises(ValueError, match=f"cost_per_unit must be {problem}"):
            build()


@pytest.mark.parametrize(("cost", "problem"), BAD_COSTS)
@pytest.mark.parametrize("name", ["cost_per_unit", "cost_bps"])
def test_cost_model_rejects_bad_costs(name: str, cost: float, problem: str) -> None:
    """Both parameters of a cost model have the same limits."""
    with pytest.raises(ValueError, match=f"{name} must be {problem}"):
        CostModel(**{name: cost})


@pytest.mark.parametrize("vol_cap", [math.nan, math.inf, 0.0, -1.0])
def test_rejects_bad_vol_cap(vol_cap: float) -> None:
    """An infinite bound would make every position zero."""
    with pytest.raises(ValueError, match="vol_cap must be a positive, finite number"):
        Portfolio.from_risk_position(prices=PRICES, risk_position=POSITIONS, aum=1e4, vola=2, vol_cap=vol_cap)


@pytest.mark.parametrize("aum", [math.nan, math.inf, 0.0])
def test_from_weights_checks_aum_before_the_simulation(aum: float) -> None:
    """The error comes without a NumPy warning from the simulation."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(NonPositiveAumError):
            Portfolio.from_weights(prices=PRICES, weights=pl.DataFrame({"A": [1.0] + [None] * 4}), aum=aum)
