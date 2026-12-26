"""Mean/std ratios of returns without variation (issue #1128)."""

from __future__ import annotations

import math
from datetime import date, timedelta

import polars as pl
import pytest

from jquantstats import Data

N = 12


def _data(asset: list[float], benchmark: list[float]) -> Data:
    """Wrap daily returns and a benchmark."""
    dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(len(asset))]
    return Data.from_returns(
        returns=pl.DataFrame({"date": dates, "A": asset}),
        benchmark=pl.DataFrame({"date": dates, "B": benchmark}),
    )


@pytest.mark.parametrize("value", [0.01, 0.0, -0.01])
def test_risk_return_ratio_is_undefined(value: float) -> None:
    """Rounding noise is not used as a standard deviation."""
    assert math.isnan(_data([value] * N, [0.005] * N).stats.risk_return_ratio()["A"])


@pytest.mark.parametrize("annualise", [False, True])
def test_information_ratio_is_undefined(annualise: bool) -> None:
    """A constant lead over the benchmark has no information ratio."""
    ratios = _data([0.01] * N, [0.005] * N).stats.information_ratio(annualise=annualise)
    assert math.isnan(ratios["A"])
    assert ratios["B"] == 0.0


def test_information_ratio_of_the_benchmark_itself_is_zero() -> None:
    """Returns equal to the benchmark give zero, as before."""
    returns = [0.01, -0.02] * (N // 2)
    assert _data(returns, returns).stats.information_ratio() == {"A": 0.0, "B": 0.0}


def test_varying_returns_are_unchanged() -> None:
    """Returns that vary keep their ratios."""
    returns = pl.Series([0.01, -0.02, 0.03, 0.0] * (N // 4))
    stats = _data(returns.to_list(), [0.0] * N).stats
    expected = returns.mean() / returns.std()
    assert stats.risk_return_ratio()["A"] == pytest.approx(expected)
    assert stats.information_ratio()["A"] == pytest.approx(expected)
