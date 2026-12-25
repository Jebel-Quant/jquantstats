"""Losses are never reported as gains (issue #1177)."""

from __future__ import annotations

import math
from datetime import date

import polars as pl
import pytest
import quantstats as qs

from jquantstats import Data

LOSING = [0.01, -0.2, 0.05, -0.1, 0.01]


def _data(returns: list[float]) -> Data:
    """Return daily data for the asset A."""
    dates = pl.date_range(date(2023, 1, 1), date(2023, 1, 1) + pl.duration(days=len(returns) - 1), eager=True)
    return Data.from_returns(pl.DataFrame({"date": dates, "A": returns}))


def test_recovery_factor_keeps_the_sign() -> None:
    """The size matches QuantStats, which reports a positive value for this loss."""
    data = _data(LOSING)
    reference = qs.stats.recovery_factor(data.all.to_pandas().set_index("date")["A"])
    assert reference > 0
    assert data.stats.recovery_factor()["A"] == pytest.approx(-reference)


@pytest.mark.parametrize("compounded", [True, False])
def test_cagr_of_a_losing_strategy(compounded: bool) -> None:
    """The growth rate of a loss is negative."""
    assert _data(LOSING).stats.cagr(compounded=compounded)["A"] < 0


def test_cagr_of_a_total_loss() -> None:
    """Losing exactly 100% is a growth rate of -100%."""
    assert _data([-0.5, -0.5]).stats.cagr(compounded=False)["A"] == -1.0


def test_cagr_beyond_a_total_loss() -> None:
    """Added-up losses above 100% have no growth rate, also after a risk-free rate."""
    data = _data([-0.5] * 6)
    assert math.isnan(data.stats.cagr(compounded=False, periods=6)["A"])
    assert math.isnan(_data([-0.5, -0.5]).stats.cagr(compounded=False, rf=0.02)["A"])
