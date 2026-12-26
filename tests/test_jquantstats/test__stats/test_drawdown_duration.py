"""Durations of drawdowns, with and without empty returns (issue #1176)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from jquantstats import Data

START = date(2023, 1, 2)
LOSS = [0.05, -0.10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 0.0]


def _data(returns: list[float | None], weekdays: bool = False) -> Data:
    """Return daily data, or data for weekdays only, for the asset A."""
    days = (START + timedelta(days=i) for i in range(2 * len(returns) + 7))
    dates = [day for day in days if not weekdays or day.weekday() < 5][: len(returns)]
    return Data.from_returns(pl.DataFrame({"date": dates, "A": pl.Series(returns, dtype=pl.Float64)}))


@pytest.mark.parametrize(
    ("returns", "expected"),
    [
        ([0.01, 0.02], 0),
        ([0.05, -0.10, 0.0, 0.3], 2),  # first day below the peak to recovery
        ([0.05, -0.10, 0.0, 0.0], 3),  # not recovered: up to and including the last day
        ([-0.5, 0.6, 0.0, 0.0, 0.0], 5),  # adds up to a gain, but compounds to a loss
        ([None, None], 0),
    ],
    ids=["none", "recovered", "open", "compounded", "empty"],
)
def test_exact_duration(returns: list[float | None], expected: int) -> None:
    """The duration counts calendar days of the compounded value below its peak."""
    assert _data(returns).stats.max_drawdown_duration() == {"A": expected}


def test_weekends_count() -> None:
    """A loss on Friday that is recovered on Monday lasts three days."""
    assert _data([0.0, 0.0, 0.0, 0.0, -0.1, 0.2], weekdays=True).stats.max_drawdown_duration() == {"A": 3}


def test_integer_index_counts_rows() -> None:
    """Without dates each row is one period."""
    data = Data(returns=pl.DataFrame({"A": LOSS}), index=pl.DataFrame({"row": range(len(LOSS))}))
    assert data.stats.max_drawdown_duration() == {"A": 7}


@pytest.mark.parametrize("empty", [[2], [4, 5], [2, 4, 7]])
def test_empty_returns_do_not_split_a_drawdown(empty: list[int]) -> None:
    """An empty return on a day without a change makes no difference."""
    gaps = _data([None if i in empty else value for i, value in enumerate(LOSS)])
    full = _data(LOSS)
    assert gaps.stats.max_drawdown_duration() == full.stats.max_drawdown_duration() == {"A": 7}
    assert gaps.stats.drawdown_details()["A"].equals(full.stats.drawdown_details()["A"])


def test_drawdown_ends_with_the_returns() -> None:
    """Empty rows before the first and after the last return are not part of a drawdown."""
    details = _data([None, None, 0.05, -0.10, None, 0.0, None, None]).stats.drawdown_details()["A"]
    assert details["start"].to_list() == [START + timedelta(days=3)]
    assert details["end"].to_list() == [None]
    assert details["duration"].to_list() == [3]


def test_agrees_with_drawdown_details() -> None:
    """The longest episode is the maximum duration for random returns with gaps."""
    rng = np.random.default_rng(0)
    for _ in range(20):
        returns = [None if rng.random() < 0.05 else float(r) for r in rng.normal(0.0004, 0.012, 300)]
        stats = _data(returns, weekdays=True).stats
        assert stats.max_drawdown_duration()["A"] == stats.drawdown_details()["A"]["duration"].max()
