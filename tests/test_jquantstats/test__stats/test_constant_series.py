"""Metrics that divide by the dispersion of a constant series (issue #1168)."""

from __future__ import annotations

import math
import warnings
from datetime import date

import numpy as np
import polars as pl
import pytest

from jquantstats import Data
from jquantstats.exceptions import DuplicateDateError

N = 400
DATES = pl.date_range(date(2023, 1, 1), date(2023, 1, 1) + pl.duration(days=N - 1), eager=True)
NOISE = np.random.default_rng(1).normal(0.0005, 0.01, N)
CONSTANTS = pytest.mark.parametrize("constant", [0.0, 0.001, -0.0003, 0.1])


def _data(returns: np.ndarray, benchmark: np.ndarray) -> Data:
    """Return one asset with a benchmark."""
    return Data.from_returns(
        pl.DataFrame({"date": DATES, "A": returns}), benchmark=pl.DataFrame({"date": DATES, "M": benchmark})
    )


@CONSTANTS
def test_constant_benchmark(constant: float) -> None:
    """Beta and everything that needs it is undefined, without a warning from NumPy."""
    data = _data(NOISE, np.full(N, constant))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        greeks = data.stats.greeks()["A"]
        values = [greeks["alpha"], greeks["beta"], data.stats.treynor_ratio()["A"], data.stats.r_squared()["A"]]
    assert all(math.isnan(value) for value in values)


def test_too_few_common_returns() -> None:
    """One common observation has no dispersion either."""
    market = np.full(N, np.nan)
    market[5] = 0.01
    data = _data(NOISE, market)
    assert math.isnan(data.stats.greeks()["A"]["beta"])
    assert math.isnan(data.stats.r_squared()["A"])


@CONSTANTS
def test_rolling_metrics(constant: float) -> None:
    """Windows are undefined while they are constant, also after a volatile start."""
    half = np.where(np.arange(N) < N // 2, NOISE, constant)
    window = 20
    first = N // 2 + window - 1

    sharpe = _data(half, NOISE)
    beta = _data(NOISE, half)
    columns = {
        "rolling_sharpe": sharpe.stats.rolling_sharpe(window)["A"],
        "alpha": beta.stats.rolling_greeks(window)["A_alpha"],
        "beta": beta.stats.rolling_greeks(window)["A_beta"],
        "sharpe chart": pl.Series(sharpe.plots.rolling_sharpe(rolling_period=window).data[0].y),
        "beta chart": pl.Series(beta.plots.rolling_beta(rolling_period=window, rolling_period2=None).data[0].y),
    }
    for name, column in columns.items():
        assert column[first:].is_nan().all(), name
        assert column[window - 1 : first].is_finite().all(), name


def test_varying_windows_are_unchanged() -> None:
    """The last window gives the same beta and Sharpe ratio as its returns alone."""
    market = np.random.default_rng(2).normal(0.0, 0.01, N)
    data = _data(NOISE, market)
    tail = data.tail(50)
    assert data.stats.rolling_greeks(50)["A_beta"][-1] == pytest.approx(tail.stats.greeks()["A"]["beta"])
    sharpe = data.stats.rolling_sharpe(50, periods_per_year=252)["A"][-1]
    assert sharpe == pytest.approx(tail.stats.sharpe(periods=252)["A"])


def test_repeated_factor_dates() -> None:
    """They would count the returns on these dates twice."""
    factors = pl.DataFrame({"day": DATES, "f": NOISE})
    data = _data(NOISE, NOISE)
    with pytest.raises(DuplicateDateError, match="'day' of DataFrame 'factors' contains 2023-01-01"):
        data.stats.factor_regression(pl.concat([factors, factors[:3]]))


def test_missing_factor_dates() -> None:
    """Rows without a date match no return, however many there are."""
    blank = pl.DataFrame({"day": [None, None], "f": [0.1, 0.2]}, schema={"day": pl.Date, "f": pl.Float64})
    factors = pl.concat([pl.DataFrame({"day": DATES, "f": NOISE}), blank])
    assert _data(NOISE, NOISE).stats.factor_regression(factors)["n_obs"].to_list() == [N, N]
