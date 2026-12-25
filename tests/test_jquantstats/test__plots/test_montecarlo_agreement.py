"""The Monte Carlo charts show the Monte Carlo statistics (issue #1120)."""

from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from jquantstats import Data

N = 300
METHODS = {"sharpe": "montecarlo_sharpe", "drawdown": "montecarlo_drawdown", "cagr": "montecarlo_cagr"}
OBSERVED = {"sharpe": "sharpe", "drawdown": "max_drawdown", "cagr": "cagr"}


def _data(returns: list[float | None]) -> Data:
    """Wrap weekly returns."""
    dates = [date(2015, 1, 2) + timedelta(weeks=i) for i in range(len(returns))]
    return Data.from_returns(returns=pl.DataFrame({"date": dates, "A": pl.Series(returns, dtype=pl.Float64)}))


@pytest.fixture
def weekly() -> Data:
    """Return weekly returns with autocorrelation."""
    noise = np.random.default_rng(1).normal(0.002, 0.02, N)
    for i in range(1, N):
        noise[i] += 0.5 * noise[i - 1]
    return _data(noise.tolist())


@pytest.mark.parametrize("metric", list(METHODS))
def test_histogram_shows_the_statistics(weekly: Data, metric: str) -> None:
    """The bars are the simulated statistics, and the line is the observed one."""
    fig = weekly.plots.montecarlo_distribution(n=50, period=N, metric=metric, seed=3)
    simulated = getattr(weekly.stats, METHODS[metric])(n=50, period=N, seed=3)["A"].to_list()
    assert list(fig.data[0].x) == pytest.approx(simulated)
    assert fig.layout.shapes[0].x0 == pytest.approx(getattr(weekly.stats, OBSERVED[metric])()["A"])


def test_fan_chart_ends_at_the_simulated_returns(weekly: Data) -> None:
    """The end points of the fan are the simulated cumulative returns."""
    fig = weekly.plots.montecarlo(n=5, period=N, seed=3)
    ends = [trace.y[-1] - 1.0 for trace in fig.data[:5]]
    assert ends == pytest.approx(weekly.stats.montecarlo(n=5, period=N - 1, seed=3)["A"].to_list())


def test_fan_chart_with_a_single_observation(weekly: Data) -> None:
    """One observation leaves only the starting point."""
    fig = weekly.plots.montecarlo(n=2, period=1)
    assert all(list(trace.y) == [1.0] for trace in fig.data)


@pytest.mark.parametrize("metric", list(METHODS))
def test_undefined_values_are_left_out(metric: str) -> None:
    """An asset without returns gets neither bars nor an observed line."""
    fig = _data([None] * 10).plots.montecarlo_distribution(n=5, period=5, metric=metric)
    assert len(fig.data[0].x) == 0
    assert not fig.layout.shapes


def test_constant_returns_have_no_sharpe_ratio() -> None:
    """Without variation there is no observed Sharpe ratio to mark, as in ``stats.sharpe``."""
    data = _data([0.0] * 10)
    assert math.isnan(data.stats.sharpe()["A"])
    assert not data.plots.montecarlo_distribution(n=5, period=5).layout.shapes
