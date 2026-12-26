"""Metrics reject parameters that make no sense instead of computing with them (issue #1226)."""

from __future__ import annotations

import inspect
from datetime import date, timedelta
from typing import Any

import numpy as np
import polars as pl
import pytest

from jquantstats import Data
from jquantstats._stats import Stats

NAN = float("nan")
INVALID: dict[str, tuple[float, ...]] = {
    "periods": (0, -1, NAN, float("inf")),
    "periods_per_year": (0, -1, NAN, float("inf")),
    "alpha": (-0.1, 1.5, NAN),
    "confidence": (-0.1, 1.5, NAN),
    "quantile": (-0.1, 1.5, NAN),
    "cutoff": (-0.1, 1.5, NAN),
    "n": (0, -1),
}
# Every public metric with one of these parameters, so that new ones are covered too.
CASES = [
    pytest.param(name, parameter, value, id=f"{name}-{parameter}={value}")
    for name, method in inspect.getmembers(Stats, inspect.isfunction)
    if not name.startswith("_")
    for parameter in inspect.signature(method).parameters
    if parameter in INVALID
    for value in INVALID[parameter]
]


@pytest.fixture(scope="module")
def data() -> Data:
    """Return two months of daily returns with a benchmark."""
    rng = np.random.default_rng(1)
    dates = pl.Series("Date", [date(2024, 1, 1) + timedelta(days=i) for i in range(60)])
    returns = pl.DataFrame({"Date": dates, "A": rng.normal(0.001, 0.01, 60)})
    benchmark = pl.DataFrame({"Date": dates, "B": rng.normal(0.0, 0.01, 60)})
    return Data.from_returns(returns, benchmark=benchmark)


def _required(name: str, data: Data) -> dict[str, Any]:
    """Return the arguments without which a metric can't be called."""
    if name == "deflated_sharpe_ratio":
        return {"n_trials": 5}
    if name == "factor_regression":
        return {"factors": data.index.with_columns(factor=pl.Series(np.linspace(-0.01, 0.01, 60)))}
    return {}


def test_the_cases_are_found() -> None:
    """The search by signature sees through the decorators."""
    assert {"sharpe", "greeks", "value_at_risk", "outliers", "tail_ratio", "worst_n_periods"} <= {
        case.values[0] for case in CASES
    }


@pytest.mark.parametrize(("name", "parameter", "value"), CASES)
def test_invalid_values_raise(data: Data, name: str, parameter: str, value: float) -> None:
    """The error is a ValueError that names the parameter."""
    with pytest.raises(ValueError, match=rf"^{parameter} must be"):
        getattr(data.stats, name)(**{parameter: value}, **_required(name, data))


@pytest.mark.parametrize("value", [0, -1, NAN])
def test_reports_reject_invalid_periods(data: Data, value: float) -> None:
    """The metrics table would otherwise be full of NaN."""
    with pytest.raises(ValueError, match=r"^periods_per_year must be"):
        data.reports.metrics(periods_per_year=value)


def test_none_is_the_default(data: Data) -> None:
    """None stands for the number of periods inferred from the dates."""
    stats = data.stats
    assert stats.sharpe(periods=None) == stats.sharpe() == stats.sharpe(periods=data._periods_per_year)


def test_numpy_numbers_are_accepted(data: Data) -> None:
    """A NumPy integer is no Python int, but a number."""
    periods: Any = np.int64(252)
    assert data.stats.volatility(periods=periods) == data.stats.volatility(periods=252)


def test_the_limits_of_a_quantile_are_valid(data: Data) -> None:
    """Quantile 0 is the smallest return, so all others are above it."""
    assert len(data.stats.outliers(quantile=0)["A"]) == 59
    assert len(data.stats.outliers(quantile=1)["A"]) == 0
