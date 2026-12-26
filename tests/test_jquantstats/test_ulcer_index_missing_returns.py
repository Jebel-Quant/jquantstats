"""The ulcer index keeps the drawdown on rows without a return (#1246)."""

from __future__ import annotations

import math
from datetime import date, timedelta

import polars as pl
import pytest

from jquantstats import Data
from jquantstats._stats import Stats


def _stats(returns: list[float | None]) -> Stats:
    """Return the stats of one asset with a return per day."""
    dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(len(returns))]
    return Data.from_returns(returns=pl.DataFrame({"date": dates, "A": returns})).stats


@pytest.mark.parametrize("gap", [[None, None], [0.0, 0.0], []])
def test_constant_drawdown(gap: list[float | None]) -> None:
    """A drawdown of 20% stays at 20%, whether its rows are empty, zero or absent."""
    stats = _stats([0.0, -0.2, 0.0, 0.0, 0.0, *gap, 0.0, 0.0, 0.0])
    assert stats.ulcer_index()["A"] == pytest.approx(0.2)
    assert stats.ulcer_performance_index()["A"] == pytest.approx(-1.0)


def test_empty_rows_equal_zero_returns() -> None:
    """An empty row is a row without a gain or a loss, also outside a drawdown."""
    returns = [0.1, None, -0.1, None, None, 0.05, 0.1, None, -0.02, 0.01]
    result, expected = (_stats(r).ulcer_index()["A"] for r in (returns, [r or 0.0 for r in returns]))
    assert result == pytest.approx(expected)


def test_empty_rows_around_the_returns_do_not_count() -> None:
    """The drawdown is not carried on after the last return of the asset."""
    result = _stats([None, None, 0.0, -0.2, 0.0, None, None, None]).ulcer_index()["A"]
    assert result == pytest.approx(math.sqrt(2 * 0.2**2 / 2))
