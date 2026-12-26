"""Flat and empty assets give NaN without a warning from NumPy (issue #1227)."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import polars as pl
import pytest

from jquantstats import Data

DAYS = pl.date_range(date(2024, 1, 1), date(2024, 6, 30), eager=True).alias("date")
RNG = np.random.default_rng(4)
FUND = pl.DataFrame([DAYS, pl.Series("A", RNG.normal(0.001, 0.01, len(DAYS)))])
MARKET = pl.DataFrame([DAYS, pl.Series("B", RNG.normal(0.0, 0.01, len(DAYS)))])

pytestmark = pytest.mark.filterwarnings("error")


def _data(returns: list[float]) -> Data:
    """Return the fund next to an asset that has only these returns, on the last days."""
    empty: list[float | None] = [None] * (len(DAYS) - len(returns))
    return Data.from_returns(FUND.with_columns(X=pl.Series(empty + returns, dtype=pl.Float64)), benchmark=MARKET)


@pytest.mark.parametrize("returns", [[], [0.01], [0.01, -0.02], [0.0] * len(DAYS)], ids=["none", "one", "two", "flat"])
def test_full_metrics(returns: list[float]) -> None:
    """The whole table is built, with the smart ratios and the greeks."""
    metrics = _data(returns).reports.metrics(mode="full")
    assert metrics["A"].is_not_null().any()


@pytest.mark.parametrize(
    ("returns", "penalty"),
    [([], 1.0), ([0.01], 1.0), ([0.01, -0.02], math.nan), ([0.0] * 5, math.nan), ([0.1, 0.2, 0.3], math.sqrt(3.0))],
    ids=["none", "one", "two", "flat", "trend"],
)
def test_autocorr_penalty(returns: list[float], penalty: float) -> None:
    """A correlation needs two different values on each side."""
    assert _data(returns).stats.autocorr_penalty()["X"] == pytest.approx(penalty, nan_ok=True)


def test_greeks_without_common_returns() -> None:
    """There is nothing to regress for the empty asset, and the other one is unaffected."""
    greeks = _data([]).stats.greeks()
    assert all(math.isnan(value) for value in greeks["X"].values())
    assert greeks["A"] == Data.from_returns(FUND, benchmark=MARKET).stats.greeks()["A"]
