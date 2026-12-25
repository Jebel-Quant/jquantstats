"""Win/loss ratios of returns without a losing period (issue #1127)."""

from __future__ import annotations

import math
from datetime import date, timedelta

import pandas as pd
import polars as pl
import pytest
import quantstats as qs

from jquantstats import Data

METHODS = ["profit_factor", "common_sense_ratio", "cpc_index"]
GAINS = [0.01, 0.02, 0.005, 0.03, 0.01, 0.012, 0.02, 0.004, 0.01, 0.03, 0.02, 0.01]
DATES = [date(2024, 1, 31) + timedelta(days=30 * i) for i in range(len(GAINS))]


def _data(returns: list[float]) -> Data:
    """Wrap monthly returns."""
    return Data.from_returns(returns=pl.DataFrame({"date": DATES, "A": returns}))


@pytest.mark.parametrize("method", METHODS)
def test_matches_quantstats_without_losses(method: str) -> None:
    """Only gains give the QuantStats values: infinite or undefined, but no error."""
    expected = getattr(qs.stats, method)(pd.Series(GAINS, index=pd.to_datetime(DATES)))
    assert getattr(_data(GAINS).stats, method)()["A"] == pytest.approx(expected, nan_ok=True)


def test_profit_factor_is_infinite_without_losses() -> None:
    """Gains without losses have no upper limit."""
    assert _data(GAINS).stats.profit_factor()["A"] == math.inf


@pytest.mark.parametrize("method", [*METHODS, "win_rate"])
def test_undefined_without_gains_and_losses(method: str) -> None:
    """All-zero returns have no ratio."""
    assert math.isnan(getattr(_data([0.0] * len(GAINS)).stats, method)()["A"])


def test_profit_factor_is_zero_without_gains() -> None:
    """Only losses give zero."""
    assert _data([-r for r in GAINS]).stats.profit_factor()["A"] == 0.0


def test_reports_work_without_losses() -> None:
    """The metrics table shows the value instead of a blank."""
    table = _data(GAINS).reports.metrics(mode="full")
    assert table.filter(pl.col("Metric") == "Profit Factor")["A"].item() == math.inf
