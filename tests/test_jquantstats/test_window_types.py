"""Rolling statistics, charts and utils accept the same window values (#1240)."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
import polars as pl
import pytest

from jquantstats import Data

FUNCTIONS = [
    ("stats", "rolling_sharpe", "rolling_period"),
    ("stats", "rolling_sortino", "rolling_period"),
    ("stats", "rolling_volatility", "rolling_period"),
    ("stats", "rolling_greeks", "rolling_period"),
    ("stats", "pct_rank", "window"),
    ("stats", "implied_volatility", "periods"),
    ("utils", "winsorise", "window"),
    ("utils", "to_volatility_adjusted_returns", "window"),
    ("plots", "rolling_sharpe", "rolling_period"),
    ("plots", "rolling_sortino", "rolling_period"),
    ("plots", "rolling_volatility", "rolling_period"),
    ("plots", "rolling_beta", "rolling_period"),
]


@pytest.fixture(scope="module")
def data() -> Data:
    """Return data with one asset and a benchmark."""
    values = np.random.default_rng(1).normal(0.0, 0.01, (60, 2))
    dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(60)]
    frame = pl.DataFrame({"date": dates, "A": values[:, 0], "M": values[:, 1]})
    return Data.from_returns(returns=frame.select("date", "A"), benchmark=frame.select("date", "M"))


def _call(data: Data, facade: str, name: str, **kwargs: Any) -> Any:
    """Call a function and return its result as plain values."""
    result = getattr(getattr(data, facade), name)(**kwargs)
    return result.to_dict(as_series=False) if isinstance(result, pl.DataFrame) else result.to_json()


@pytest.mark.parametrize(("facade", "name", "parameter"), FUNCTIONS)
def test_numpy_integers_are_accepted(data: Data, facade: str, name: str, parameter: str) -> None:
    """An integer of numpy gives the same result as one of Python."""
    result, expected = (repr(_call(data, facade, name, **{parameter: window})) for window in (np.int64(20), 20))
    assert result == expected


@pytest.mark.parametrize("window", [0, -1, 12.5])
@pytest.mark.parametrize(("facade", "name", "parameter"), FUNCTIONS)
def test_other_values_are_rejected(data: Data, facade: str, name: str, parameter: str, window: float) -> None:
    """A window that is not a positive whole number raises an error that names the parameter."""
    with pytest.raises(ValueError, match=parameter):
        _call(data, facade, name, **{parameter: window})


def test_implied_volatility_accepts_a_whole_float(data: Data) -> None:
    """The periods are often a float, as for the other annualised metrics."""
    result, expected = (data.stats.implied_volatility(periods=periods) for periods in (20.0, 20))
    assert isinstance(result, pl.DataFrame)
    assert result.equals(expected)
