"""Every default annualisation follows the frequency of the data (issue #1119)."""

from __future__ import annotations

import math
import re
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from jquantstats import Data

N = 300


@pytest.fixture(params=[7, 30], ids=["weekly", "monthly"])
def data(request: pytest.FixtureRequest) -> Data:
    """Return a series that is not daily."""
    dates = [date(2000, 1, 7) + timedelta(days=request.param * i) for i in range(N)]
    returns = np.random.default_rng(1).normal(0.003, 0.02, N)
    return Data.from_returns(returns=pl.DataFrame({"date": dates, "A": returns}))


def _report_value(metrics: pl.DataFrame, label: str) -> float:
    """Return one cell of the report table."""
    return metrics.filter(pl.col("Metric") == label)["A"][0]


def test_report_table_matches_the_statistics(data: Data) -> None:
    """The report annualises like ``data.stats``."""
    metrics = data.reports.metrics(mode="full")
    stats = data.stats
    assert _report_value(metrics, "Sharpe") == pytest.approx(stats.sharpe()["A"])
    assert _report_value(metrics, "Sortino") == pytest.approx(stats.sortino()["A"])
    assert _report_value(metrics, "Calmar") == pytest.approx(stats.calmar()["A"])
    assert _report_value(metrics, "CAGR") == pytest.approx(100 * stats.cagr()["A"])
    assert _report_value(metrics, "Volatility (ann.)") == pytest.approx(100 * stats.volatility()["A"])


def test_an_explicit_factor_still_wins(data: Data) -> None:
    """Passing 252 gives the QuantStats convention."""
    metrics = data.reports.metrics(periods_per_year=252)
    assert _report_value(metrics, "Sharpe") == pytest.approx(data.stats.sharpe(periods=252)["A"])


@pytest.mark.parametrize("name", ["rolling_sharpe", "rolling_sortino", "rolling_volatility"])
def test_rolling_charts_match_the_statistics(data: Data, name: str) -> None:
    """The last point of each rolling chart equals the rolling statistic."""
    expected = getattr(data.stats, name)(rolling_period=50)["A"][-1]
    assert getattr(data.plots, name)(rolling_period=50).data[0].y[-1] == pytest.approx(expected)
    explicit = getattr(data.plots, name)(rolling_period=50, periods_per_year=252).data[0].y[-1]
    assert explicit == pytest.approx(expected * math.sqrt(252 / data.stats.periods_per_year))


def test_report_charts_use_the_factor_of_the_report(data: Data, monkeypatch: pytest.MonkeyPatch) -> None:
    """A factor passed to ``full`` reaches the rolling charts too."""
    seen = []
    original = type(data.plots).rolling_sharpe

    def _spy(self: object, *args: object, **kwargs: object) -> object:
        """Record the factor and draw the chart."""
        seen.append(kwargs["periods_per_year"])
        return original(self, *args, **kwargs)

    monkeypatch.setattr(type(data.plots), "rolling_sharpe", _spy)
    html = data.reports.full(periods_per_year=100)
    assert seen == [100]
    assert re.search("Rolling Sharpe", html)


def test_rar_and_implied_volatility_follow_the_data(data: Data) -> None:
    """The two statistics that had a fixed 252 use the inferred frequency."""
    stats = data.stats
    assert stats.rar()["A"] == pytest.approx(stats.cagr()["A"] / stats.exposure()["A"])
    per_year = stats.periods_per_year
    logs = (1.0 + data.returns["A"]).log()
    expected = logs.tail(round(per_year)).std() * math.sqrt(per_year)
    assert stats.implied_volatility()["A"][-1] == pytest.approx(expected)
