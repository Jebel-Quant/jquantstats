"""Winning and losing streaks skip missing returns (#1239)."""

from __future__ import annotations

from datetime import date, timedelta

import polars as pl
import pytest

from jquantstats import Data


@pytest.mark.parametrize(
    ("returns", "streak"),
    [
        ([0.01, 0.02, None, None, 0.01, -0.01, 0.01], 3),
        ([None, 0.01, None, 0.02, None], 2),
        ([0.01, None, 0.0, 0.01, 0.02], 2),
        ([0.01, 0.02, -0.01, 0.01], 2),
        ([None, None, None], 0),
    ],
)
def test_streaks_skip_missing_returns(returns: list[float | None], streak: int) -> None:
    """A missing return does not end a streak, but a return of zero does."""
    dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(len(returns))]
    wins = pl.Series("A", returns, dtype=pl.Float64)
    frame = pl.DataFrame({"date": dates, "A": wins, "B": -wins})
    stats = Data.from_returns(returns=frame).stats
    assert stats.consecutive_wins()["A"] == streak
    assert stats.consecutive_losses()["B"] == streak
