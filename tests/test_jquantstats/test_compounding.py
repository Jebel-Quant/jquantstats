"""Returns below -100% are never compounded (issue #1121)."""

from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from jquantstats import Data
from jquantstats.exceptions import ReturnBelowMinusOneError

N = 120
COMPOUNDING_STATS = [
    "annual_breakdown",
    "avg_drawdown",
    "cagr",
    "calmar",
    "comp",
    "compsum",
    "conditional_drawdown_at_risk",
    "distribution",
    "drawdown",
    "drawdown_details",
    "drawdown_value_at_risk",
    "expected_drawdown",
    "expected_return",
    "geometric_mean",
    "implied_volatility",
    "max_drawdown",
    "montecarlo",
    "montecarlo_cagr",
    "montecarlo_drawdown",
    "monthly_returns",
    "monthly_win_rate",
    "rar",
    "recovery_factor",
    "serenity_index",
    "summary",
    "tail_drawdown_ratio",
    "treynor_ratio",
    "ulcer_index",
    "ulcer_performance_index",
]
OTHER_STATS = ["avg_return", "kurtosis", "omega", "sharpe", "skew", "sortino", "value_at_risk", "volatility", "worst"]
COMPOUNDING_PLOTS = [
    "compare",
    "distribution",
    "drawdown",
    "drawdowns_periods",
    "earnings",
    "log_returns",
    "montecarlo",
    "monthly_heatmap",
    "monthly_returns",
    "returns",
    "snapshot",
    "yearly_returns",
]
COMPOUNDING_UTILS = ["group_returns", "to_log_returns", "to_prices"]


def _data(shock: float) -> Data:
    """Return daily returns with one extreme value, and an ordinary benchmark."""
    rng = np.random.default_rng(0)
    returns = rng.normal(0.001, 0.01, N)
    returns[60] = shock
    dates = [date(2023, 1, 2) + timedelta(days=i) for i in range(N)]
    return Data.from_returns(
        returns=pl.DataFrame({"date": dates, "A": returns}),
        benchmark=pl.DataFrame({"date": dates, "B": rng.normal(0.001, 0.01, N)}),
    )


@pytest.fixture
def broken() -> Data:
    """Return data with a return of -150%."""
    return _data(-1.5)


@pytest.mark.parametrize("name", COMPOUNDING_STATS)
def test_compounding_statistics_raise(broken: Data, name: str) -> None:
    """No statistic that compounds returns a number."""
    with pytest.raises(ReturnBelowMinusOneError, match=r"-150\.00%") as caught:
        getattr(broken.stats, name)()
    assert (caught.value.column, caught.value.value) == ("A", -1.5)


@pytest.mark.parametrize("name", OTHER_STATS)
def test_other_statistics_still_work(broken: Data, name: str) -> None:
    """Statistics that do not compound stay available."""
    assert math.isfinite(getattr(broken.stats, name)()["A"])


@pytest.mark.parametrize("name", COMPOUNDING_PLOTS)
def test_compounding_charts_raise(broken: Data, name: str) -> None:
    """No chart draws a compounded curve."""
    with pytest.raises(ReturnBelowMinusOneError):
        getattr(broken.plots, name)()


@pytest.mark.parametrize("name", COMPOUNDING_UTILS)
def test_compounding_utilities_raise(broken: Data, name: str) -> None:
    """The utilities follow the same rule."""
    with pytest.raises(ReturnBelowMinusOneError):
        getattr(broken.utils, name)()


def test_reports_resampling_and_capture_raise(broken: Data) -> None:
    """Reports raise instead of leaving rows blank."""
    benchmark = pl.Series([-0.01] * N)
    for request in (
        broken.reports.metrics,
        broken.reports.full,
        broken.resample,
        lambda: broken.stats.down_capture(benchmark),
        lambda: broken.stats.compare(aggregate="ME"),
        lambda: broken.stats.expected_return(aggregate="monthly"),
        lambda: broken.stats.implied_volatility(annualize=False),
        lambda: broken.plots.montecarlo_distribution(metric="cagr"),
    ):
        with pytest.raises(ReturnBelowMinusOneError):
            request()


def test_summing_instead_of_compounding_still_works(broken: Data) -> None:
    """``compounded=False`` adds returns up, which is defined for any return."""
    assert broken.stats.monthly_returns(compounded=False)["A"].height == 1
    assert broken.stats.distribution(compounded=False)["A"]
    assert broken.stats.compare(aggregate="ME", compounded=False)["A"].height > 0
    # The returns add up to a loss above 100%, which has no growth rate either (issue #1177).
    assert broken.returns["A"].sum() < -1.0
    assert math.isnan(broken.stats.cagr(compounded=False)["A"])
    assert math.isfinite(_data(-0.5).stats.cagr(compounded=False)["A"])
    assert broken.utils.group_returns(compounded=False).height > 0
    assert broken.plots.montecarlo_distribution(n=5, metric="sharpe").data
    for name in ("distribution", "earnings", "monthly_heatmap", "monthly_returns", "yearly_returns"):
        assert getattr(broken.plots, name)(compounded=False).data


def test_expected_return_compounds_the_summed_periods(broken: Data) -> None:
    """The geometric mean compounds the period sums, so these must not fall below -100% either."""
    with pytest.raises(ReturnBelowMinusOneError) as caught:
        broken.stats.expected_return(aggregate="monthly", compounded=False)
    assert caught.value.column == "A"
    assert math.isfinite(_data(-0.5).stats.expected_return(aggregate="monthly", compounded=False)["A"])


@pytest.mark.parametrize("rf", [0.0, 0.05])
def test_a_total_loss_is_accepted(rf: float) -> None:
    """A return of exactly -100% is a total loss, also after the risk-free rate."""
    data = _data(-1.0)
    assert data.stats.cagr(rf=rf)["A"] == -1.0
    assert data.stats.max_drawdown()["A"] == -1.0
    assert data.stats.calmar()["A"] == -1.0
    assert data.reports.metrics().height > 0
