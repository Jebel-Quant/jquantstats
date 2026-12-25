"""Metrics of assets that start later or end earlier than the others (issue #1175)."""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable
from datetime import date

import numpy as np
import polars as pl
import pytest

from jquantstats import Data
from jquantstats._stats import Stats

N = 300
DATES = pl.date_range(date(2023, 1, 1), date(2023, 1, 1) + pl.duration(days=N - 1), eager=True)
RNG = np.random.default_rng(3)
MARKET = pl.Series(RNG.normal(0.0005, 0.01, N))
RETURNS = pl.Series(0.5 * MARKET.to_numpy() + RNG.normal(0.001, 0.008, N))
EMPTY = pl.Series([None], dtype=pl.Float64)

# Arguments for metrics that need one.
ARGUMENTS = {"deflated_sharpe_ratio": {"n_trials": 5}}


def _data(dates: pl.Series, returns: pl.Series, market: pl.Series) -> Data:
    """Return an asset A with a benchmark M."""
    return Data.from_returns(
        pl.DataFrame({"date": dates, "A": returns}), benchmark=pl.DataFrame({"date": dates, "M": market})
    )


def _numbers(data: Data) -> dict[str, float]:
    """Return every metric of the asset A that is a single number."""
    numbers = {}
    for name, method in inspect.getmembers(Stats, inspect.isfunction):
        required = [p for p in list(inspect.signature(method).parameters.values())[1:] if p.default is p.empty]
        required = [p for p in required if p.kind is p.POSITIONAL_OR_KEYWORD and p.name != "series"]
        static = isinstance(inspect.getattr_static(Stats, name), staticmethod)
        if static or name.startswith(("_", "montecarlo")) or (required and name not in ARGUMENTS):
            continue
        result = getattr(data.stats, name)(**ARGUMENTS.get(name, {}))
        if isinstance(result, dict) and isinstance(result.get("A"), int | float):
            numbers[name] = float(result["A"])
    return numbers


@pytest.mark.parametrize(("start", "end"), [(100, N), (0, 200), (60, 240)], ids=["late", "early", "both"])
def test_metrics_are_the_same_as_alone(start: int, end: int) -> None:
    """The empty rows before the first and after the last return make no difference."""
    row = pl.arange(0, N, eager=True)
    inside = (row >= start) & (row < end)
    returns = pl.select(pl.when(inside).then(RETURNS)).to_series()
    together = _numbers(_data(DATES, returns, MARKET))
    alone = _numbers(_data(DATES[start:end], RETURNS[start:end], MARKET[start:end]))

    assert {"cagr", "calmar", "treynor_ratio", "rar", "ulcer_index", "serenity_index", "exposure"} <= together.keys()
    assert together == pytest.approx(alone, nan_ok=True)


def test_gaps_in_between_count_as_time() -> None:
    """An empty return has the same effect on time as a return of zero."""
    row = pl.arange(0, N, eager=True)
    gaps = (row >= 100) & (row < 150)
    empty = _data(DATES, pl.select(pl.when(~gaps).then(RETURNS)).to_series(), MARKET).stats
    zero = _data(DATES, pl.select(pl.when(~gaps).then(RETURNS).otherwise(0.0)).to_series(), MARKET).stats
    for name in ("cagr", "calmar", "exposure"):
        assert getattr(empty, name)()["A"] == pytest.approx(getattr(zero, name)()["A"]), name


@pytest.mark.parametrize("name", ["cagr", "calmar", "treynor_ratio", "ulcer_index", "ulcer_performance_index"])
@pytest.mark.parametrize("returns", [[], [0.01]], ids=["none", "one"])
def test_too_few_returns(name: str, returns: list[float]) -> None:
    """Without a track record there is no result; one return only has a growth rate."""
    padded = pl.concat([pl.Series(returns, dtype=pl.Float64), *[EMPTY] * (N - len(returns))])
    value: Callable[[], dict[str, float]] = getattr(_data(DATES, padded, MARKET).stats, name)
    assert math.isnan(value()["A"]) == (name != "cagr" or not returns)


def test_no_returns_means_no_exposure() -> None:
    """An asset without returns is never invested."""
    assert _data(DATES, pl.concat([EMPTY] * N), MARKET).stats.exposure()["A"] == 0.0
