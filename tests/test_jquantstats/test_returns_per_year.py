"""Metrics are annualised with the number of returns per year, not of rows (#1238)."""

from __future__ import annotations

import math
from datetime import date, timedelta
from typing import Any

import numpy as np
import polars as pl
import pytest

from jquantstats import Data

ROWS = 4 * 365  # from Monday 2022-01-03
DATES = [date(2022, 1, 3) + timedelta(days=i) for i in range(ROWS - 2)]  # to Tuesday 2025-12-30


def _column(seed: int) -> list[float | None]:
    """Return random returns, without any on weekends."""
    values = np.random.default_rng(seed).normal(0.0005, 0.01, len(DATES))
    return [None if day.weekday() >= 5 else float(value) for day, value in zip(DATES, values, strict=True)]


FRAME = pl.DataFrame({"date": DATES, "A": _column(1), "M": _column(2)})


def _data(frame: pl.DataFrame) -> Data:
    """Build a Data object with the asset A and the benchmark M."""
    return Data.from_returns(returns=frame.select("date", "A"), benchmark=frame.select("date", "M"))


@pytest.fixture(scope="module")
def gaps() -> Data:
    """Return data with a row for every calendar day."""
    return _data(FRAME)


@pytest.fixture(scope="module")
def dense() -> Data:
    """Return the same data without the empty rows."""
    return _data(FRAME.drop_nulls())


@pytest.mark.parametrize(
    ("metric", "kwargs"),
    [
        ("sharpe", {}),
        ("sharpe_variance", {}),
        ("deflated_sharpe_ratio", {"n_trials": 5, "trials_sharpe_variance": 0.5}),
        ("min_track_record_length", {"target_sharpe": 0.1}),
        ("sortino", {}),
        ("adjusted_sortino", {}),
        ("smart_sharpe", {}),
        ("smart_sortino", {}),
        ("omega", {"rf": 0.03, "required_return": 0.02}),
        ("geometric_mean", {"annualize": True}),
        ("volatility", {}),
        ("mad", {}),
        ("information_ratio", {"annualise": True}),
        ("greeks", {}),
    ],
)
def test_empty_rows_do_not_change_the_annualisation(
    gaps: Data, dense: Data, metric: str, kwargs: dict[str, Any]
) -> None:
    """The metric is the same with and without the empty rows."""
    result, expected = (getattr(data.stats, metric)(**kwargs)["A"] for data in (gaps, dense))
    assert result == pytest.approx(expected)


def test_factor_regression(gaps: Data, dense: Data) -> None:
    """The annualised alpha of a regression is the same with and without the empty rows."""
    factors = FRAME.drop_nulls().select("date", factor="M")
    alpha = [data.stats.factor_regression(factors)["alpha"].to_list() for data in (gaps, dense)]
    assert alpha[0] == pytest.approx(alpha[1])


@pytest.mark.parametrize("metric", ["montecarlo_sharpe", "montecarlo_cagr"])
def test_montecarlo(gaps: Data, dense: Data, metric: str) -> None:
    """The same draws give the same simulated metric."""
    result, expected = (getattr(data.stats, metric)(n=20, seed=3)["A"].to_list() for data in (gaps, dense))
    assert result == pytest.approx(expected)


def test_montecarlo_chart(gaps: Data, dense: Data) -> None:
    """The observed Sharpe ratio in the chart is the same."""
    lines = [
        data.plots.montecarlo_distribution(n=5, metric="sharpe", seed=3).layout.shapes[0].x0 for data in (gaps, dense)
    ]
    assert lines[0] == pytest.approx(lines[1])


def test_rolling_metrics(gaps: Data, dense: Data) -> None:
    """Rolling statistics and charts use the number of returns per year."""
    annual = dense.stats.periods_per_year
    assert annual == pytest.approx(261, abs=0.5)
    for name in ("rolling_sharpe", "rolling_sortino", "rolling_volatility"):
        expected = getattr(gaps.stats, name)(periods_per_year=annual)["A"].to_list()
        assert getattr(gaps.stats, name)()["A"].to_list() == pytest.approx(expected)
        chart = getattr(gaps.plots, name)().data[0].y
        assert chart[-1] == pytest.approx(expected[-1])
    alpha = [gaps.stats.rolling_greeks(periods_per_year=ppy)["A_alpha"].to_list() for ppy in (None, annual)]
    assert alpha[0] == pytest.approx(alpha[1])


def test_implied_volatility(gaps: Data) -> None:
    """The window is one year of rows, and the annualisation counts returns."""
    logs = FRAME["A"].tail(365).log1p()
    expected = logs.std() * math.sqrt(gaps.stats.periods_per_year * (FRAME["A"].count() - 1) / (len(DATES) - 1))
    assert gaps.stats.implied_volatility()["A"][-1] == pytest.approx(expected)


def test_metrics_that_depend_on_time_count_rows(gaps: Data, dense: Data) -> None:
    """An empty row still counts as time, so CAGR and Calmar ratio stay correct."""
    assert gaps.stats.periods_per_year == pytest.approx(365)
    for metric in ("cagr", "calmar", "treynor_ratio"):
        result, expected = (getattr(data.stats, metric)()["A"] for data in (gaps, dense))
        assert result == pytest.approx(expected, rel=2e-3)


@pytest.mark.parametrize("compounded", [True, False])
@pytest.mark.parametrize("periods", [None, 365])
def test_cagr_subtracts_the_full_risk_free_rate(gaps: Data, dense: Data, periods: int | None, compounded: bool) -> None:
    """The risk-free rate is spread over the returns that exist (#1244)."""
    # The same number of years, whether counted in 365 rows or in 261 returns.
    result = gaps.stats.cagr(rf=0.05, periods=periods, compounded=compounded)["A"]
    assert result == pytest.approx(dense.stats.cagr(rf=0.05, compounded=compounded)["A"], rel=2e-3)


def test_summary_and_breakdown(gaps: Data, dense: Data) -> None:
    """The summary and every year of the breakdown use the number of returns per year of all data."""
    for table in ("summary", "annual_breakdown"):
        result, expected = (
            getattr(data.stats, table)().filter(pl.col("metric").is_in(["sharpe", "volatility"]))["A"].to_list()
            for data in (gaps, dense)
        )
        assert result == pytest.approx(expected)


@pytest.mark.parametrize("rf", [0.0, 0.04])
def test_report(gaps: Data, dense: Data, rf: float) -> None:
    """The report shows the same annualised values, also after a risk-free rate."""
    result, expected = (
        dict(data.reports.metrics(mode="full", rf=rf).select("Metric", "A").iter_rows()) for data in (gaps, dense)
    )
    for row in ("Sharpe", "Sortino", "Smart Sharpe", "Volatility (ann.)", "3Y (ann.)", "Omega"):
        assert result[row] == pytest.approx(expected[row]), row


def test_each_asset_has_its_own_number() -> None:
    """An asset that trades every day is annualised with 365 returns next to one that does not."""
    daily = np.random.default_rng(5).normal(0.0005, 0.01, len(DATES)).tolist()
    data = Data.from_returns(returns=FRAME.select("date", "A").with_columns(coin=pl.Series(daily)))
    ratio = {k: v / data.stats.volatility(annualize=False)[k] for k, v in data.stats.volatility().items()}
    assert ratio["coin"] ** 2 == pytest.approx(365)
    assert ratio["A"] ** 2 == pytest.approx(261, abs=0.5)


def test_explicit_number_is_used_as_given(gaps: Data) -> None:
    """The share of empty rows does not change a number that the user passes."""
    assert gaps.stats.volatility(periods=252)["A"] == pytest.approx(FRAME["A"].std() * math.sqrt(252))
