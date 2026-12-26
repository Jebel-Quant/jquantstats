"""The lags of the autocorrelation count returns, not rows (#1247)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from jquantstats import Data


@pytest.fixture(scope="module")
def frame() -> pl.DataFrame:
    """Return autocorrelated returns with a row for every day and none on weekends."""
    noise = np.random.default_rng(1).normal(0.0, 0.01, 500)
    returns = noise.copy()
    for i in range(1, len(returns)):
        returns[i] = 0.5 * returns[i - 1] + noise[i]
    values = iter(returns.tolist())
    dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(700)]
    return pl.DataFrame({"date": dates, "A": [None if day.weekday() >= 5 else next(values) for day in dates]})


def test_empty_rows_do_not_change_the_autocorrelation(frame: pl.DataFrame) -> None:
    """All lags are the same with and without the empty rows."""
    gaps, dense = (Data.from_returns(returns=returns).stats for returns in (frame, frame.drop_nulls()))
    assert gaps.acf(nlags=10).equals(dense.acf(nlags=10))
    assert [gaps.autocorr(lag=lag) for lag in (1, 3)] == [dense.autocorr(lag=lag) for lag in (1, 3)]


def test_lag_counts_returns(frame: pl.DataFrame) -> None:
    """Friday and the following Monday are one lag apart."""
    returns = frame["A"].drop_nulls().to_numpy()
    expected = np.corrcoef(returns[1:], returns[:-1])[0, 1]
    assert Data.from_returns(returns=frame).stats.autocorr()["A"] == pytest.approx(expected)


def test_lag_beyond_the_returns_is_undefined(frame: pl.DataFrame) -> None:
    """A lag as long as the number of returns leaves nothing to compare, although there are more rows."""
    assert np.isnan(Data.from_returns(returns=frame).stats.autocorr(lag=500)["A"])
