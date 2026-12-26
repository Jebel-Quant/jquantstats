"""Statements of the FAQ about undated data and metrics without losses (#1258)."""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from jquantstats import Data, Portfolio
from jquantstats.exceptions import DatesRequiredError, MissingDateColumnError

FAQ = Path(__file__).parents[2] / "docs" / "faq.md"


@pytest.fixture(scope="module")
def undated() -> Data:
    """Return 600 returns of one asset and a benchmark, with row numbers instead of dates."""
    returns = np.random.default_rng(0).normal(0.001, 0.01, 600)
    frame = pl.DataFrame({"row": range(600), "A": returns})
    return Data.from_returns(frame, benchmark=frame.select("row", B=pl.col("A") / 2), date_col="row")


def _needs_dates(data: Data) -> set[str]:
    """Call every method of ``stats`` and ``plots`` and return those that need dates."""
    found = set()
    for accessor in ("stats", "plots"):
        owner = getattr(data, accessor)
        for name in dir(owner):
            method = None if name.startswith("_") else getattr(owner, name)
            if not callable(method):
                continue
            try:
                method()
            except DatesRequiredError:
                found.add(f"{accessor}.{name}")
            except TypeError as error:
                # Methods with required arguments cannot be called here.
                assert "required" in str(error), name  # noqa: PT017
    return found


def test_the_faq_lists_every_method_that_needs_dates(undated: Data) -> None:
    """The bullet points name exactly the methods that raise."""
    section = FAQ.read_text(encoding="utf-8").split("### `DatesRequiredError")[1].split("\n---")[0]
    bullets = section[section.index("\n- ") : section.index("`stats.monthly_win_rate`")]
    assert set(re.findall(r"`((?:stats|plots)\.\w+)`", bullets)) == _needs_dates(undated)


def test_yearly_and_monthly_statistics_without_dates(undated: Data) -> None:
    """The win rate is NaN, and 600 rows are three years of up to 252 rows."""
    assert math.isnan(undated.stats.monthly_win_rate()["A"])
    assert undated.stats.annual_breakdown()["year"].unique().sort().to_list() == [1, 2, 3]


def test_portfolio_without_dates() -> None:
    """The four charts and the monthly table fail, all other charts work."""
    returns = np.random.default_rng(0).normal(0.001, 0.01, (600, 2))
    prices = pl.DataFrame(100 * np.cumprod(1 + returns, axis=0), schema=["A", "B"])
    portfolio = Portfolio.from_position(prices=prices, position=prices * 0 + 1.0, aum=1e6)
    failed = set()
    for name in (name for name in dir(portfolio.plots) if name[0] != "_" and name != "group_attribution_plot"):
        chart = getattr(portfolio.plots, name)
        if callable(chart):
            try:
                chart()
            except (MissingDateColumnError, pl.exceptions.ColumnNotFoundError):
                failed.add(name)
    assert failed == {
        "snapshot",
        "lagged_performance_plot",
        "smoothed_holdings_performance_plot",
        "monthly_returns_heatmap",
    }
    assert portfolio.plots.correlation_heatmap() is not None
    with pytest.raises(MissingDateColumnError):
        _ = portfolio.monthly


def test_metrics_without_losses() -> None:
    """The profit factor is infinite, the other two are NaN."""
    stats = Data.from_returns(pl.DataFrame({"row": [0, 1, 2], "A": [0.01, 0.02, 0.03]}), date_col="row").stats
    assert stats.profit_factor()["A"] == math.inf
    assert math.isnan(stats.payoff_ratio()["A"])
    assert math.isnan(stats.kelly_criterion()["A"])
