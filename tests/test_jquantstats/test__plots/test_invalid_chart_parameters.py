"""The charts of Data reject parameters that make no sense (issue #1231)."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
import polars as pl
import pytest

from jquantstats import Data

ROLLING = ["rolling_sharpe", "rolling_sortino", "rolling_volatility"]


@pytest.fixture(scope="module")
def data() -> Data:
    """Return 60 days of returns with a benchmark."""
    rng = np.random.default_rng(1)
    dates = pl.Series("Date", [date(2024, 1, 1) + timedelta(days=i) for i in range(60)])
    returns = pl.DataFrame({"Date": dates, "A": rng.normal(0.001, 0.01, 60)})
    benchmark = pl.DataFrame({"Date": dates, "B": rng.normal(0.0, 0.01, 60)})
    return Data.from_returns(returns, benchmark=benchmark)


@pytest.mark.parametrize("window", [0, -1, 1.5])
@pytest.mark.parametrize(
    ("chart", "parameter"),
    [*((chart, "rolling_period") for chart in [*ROLLING, "rolling_beta"]), ("rolling_beta", "rolling_period2")],
)
def test_windows_are_positive_integers(data: Data, chart: str, parameter: str, window: float) -> None:
    """A window of 0 drew an empty line, and a negative one overflowed."""
    with pytest.raises(ValueError, match=rf"^{parameter} must be a positive integer, got {window}$"):
        getattr(data.plots, chart)(**{parameter: window})


@pytest.mark.parametrize("periods", [0, -1, float("nan")])
@pytest.mark.parametrize("chart", ROLLING)
def test_periods_per_year_are_positive(data: Data, chart: str, periods: float) -> None:
    """Zero periods per year drew a flat line at zero."""
    with pytest.raises(ValueError, match=r"^periods_per_year must be a positive finite number"):
        getattr(data.plots, chart)(periods_per_year=periods)


@pytest.mark.parametrize("n", [0, -1])
def test_at_least_one_drawdown(data: Data, n: int) -> None:
    """A negative number marked all drawdowns but the smallest ones."""
    with pytest.raises(ValueError, match=rf"^n must be at least 1, got {n}$"):
        data.plots.drawdowns_periods(n=n)


@pytest.mark.parametrize("chart", ROLLING)
def test_valid_parameters(data: Data, chart: str) -> None:
    """None is the default, and a NumPy integer is a valid window."""
    window: Any = np.int64(20)
    draw = getattr(data.plots, chart)
    assert draw(rolling_period=window, periods_per_year=None).to_json() == draw(rolling_period=20).to_json()


def test_one_window_for_beta(data: Data) -> None:
    """The second window stays optional."""
    assert len(data.plots.rolling_beta(rolling_period=20, rolling_period2=None).data) == 1
