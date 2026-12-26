"""Capture ratios compare an asset and the benchmark over the same periods (issue #1166)."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import polars as pl
import pytest

from jquantstats import Data

N = 200
DATES = pl.date_range(date(2024, 1, 1), date(2024, 1, 1) + pl.duration(days=N - 1), eager=True)
# The first half is more volatile, so its average differs from that of the second.
MARKET = np.random.default_rng(1).normal(0.0, 0.01, N) * np.where(np.arange(N) < N // 2, 3.0, 1.0)
METHODS = pytest.mark.parametrize("method", ["up_capture", "down_capture"])


def _capture(method: str, asset: pl.Series, benchmark: pl.Series) -> float:
    """Return the capture ratio of one asset."""
    data = Data.from_returns(pl.DataFrame({"date": DATES, "A": asset}))
    return float(getattr(data.stats, method)(benchmark)["A"])


@METHODS
@pytest.mark.parametrize("known", [slice(0, N), slice(N // 2, N), slice(0, N // 2), slice(0, N, 3)])
def test_benchmark_captures_itself(method: str, known: slice) -> None:
    """The ratio is 1, whenever the asset starts or stops and with gaps."""
    values = np.full(N, np.nan)
    values[known] = MARKET[known]
    assert _capture(method, pl.Series(values), pl.Series(MARKET)) == pytest.approx(1.0)


@METHODS
@pytest.mark.parametrize("missing", [None, math.nan])
def test_missing_benchmark_returns(method: str, missing: float | None) -> None:
    """They are left out, as null and as NaN."""
    benchmark = pl.Series([missing] * 50 + MARKET[50:].tolist(), dtype=pl.Float64, strict=False)
    assert _capture(method, pl.Series(MARKET), benchmark) == pytest.approx(1.0)


@METHODS
def test_no_common_period(method: str) -> None:
    """There is nothing to compare."""
    asset = pl.Series([0.01] * 10 + [None] * (N - 10), dtype=pl.Float64)
    benchmark = pl.Series([0.0] * 10 + MARKET[10:].tolist())
    assert math.isnan(_capture(method, asset, benchmark))


def test_benchmark_mean_of_zero() -> None:
    """A benchmark that moves by less than the rounding error gives no ratio."""
    assert math.isnan(_capture("up_capture", pl.Series(MARKET), pl.Series([1e-18] * N)))
