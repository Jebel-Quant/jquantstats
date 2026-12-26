"""The utilities reject parameters that make no sense (issue #1232)."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
import polars as pl
import pytest

from jquantstats import Data, Portfolio

DATES = pl.Series("date", [date(2024, 1, 1) + timedelta(days=i) for i in range(60)])
RETURNS = np.random.default_rng(1).normal(0.001, 0.01, 60)


def _data() -> Data:
    """Return 60 days of returns."""
    return Data.from_returns(pl.DataFrame({"date": DATES, "A": RETURNS}), date_col="date")


def _portfolio() -> Portfolio:
    """Return a portfolio that holds one asset."""
    prices = pl.DataFrame({"date": DATES, "A": 100.0 * np.cumprod(1.0 + RETURNS)})
    return Portfolio.from_cash_position(prices, prices.with_columns(A=pl.lit(1000.0)), aum=1e5)


@pytest.fixture(params=[_data, _portfolio], ids=["data", "portfolio"])
def utils(request: pytest.FixtureRequest) -> Any:
    """Both facades offer the same utilities."""
    return request.param().utils


@pytest.mark.parametrize("window", [0, -1, 1.5])
@pytest.mark.parametrize("method", ["winsorise", "to_volatility_adjusted_returns"])
def test_windows_are_positive_integers(utils: Any, method: str, window: float) -> None:
    """A window of 0 did nothing or gave only empty values."""
    with pytest.raises(ValueError, match=r"^window must be a positive integer$"):
        getattr(utils, method)(window=window)


@pytest.mark.parametrize("n_sigma", [-1.0, float("nan")])
def test_n_sigma_is_not_negative(utils: Any, n_sigma: float) -> None:
    """A negative value swapped the lower and the upper bound."""
    with pytest.raises(ValueError, match=r"^n_sigma must not be negative or NaN"):
        utils.winsorise(n_sigma=n_sigma)


@pytest.mark.parametrize("nperiods", [0, -1, float("nan")])
def test_nperiods_is_positive(utils: Any, nperiods: float) -> None:
    """A negative number added the risk-free rate instead of subtracting it."""
    with pytest.raises(ValueError, match=r"^nperiods must be a positive finite number"):
        utils.to_excess_returns(rf=0.05, nperiods=nperiods)


def test_without_nperiods_the_rate_is_per_period() -> None:
    """None leaves the rate as it is."""
    excess = _data().utils.to_excess_returns(rf=0.001)["A"]
    assert excess.to_list() == (pl.Series(RETURNS) - 0.001).to_list()


def test_numpy_integers_are_valid_windows(utils: Any) -> None:
    """A NumPy integer is no Python int, but an integer."""
    assert utils.winsorise(window=np.int64(7)).equals(utils.winsorise(window=7))
