"""Charts of data without dates are drawn over row numbers (#1261)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from jquantstats import CostModel, Data, Portfolio
from jquantstats.exceptions import DatesRequiredError

ROWS = 60
CHARTS = ["snapshot", "lagged_performance_plot", "smoothed_holdings_performance_plot"]


def _portfolio(index: list[int] | list[date] | None) -> Portfolio:
    """Return a portfolio with trading costs, whose date column is *index*, if any."""
    returns = np.random.default_rng(0).normal(0.001, 0.01, (ROWS, 2))
    prices = pl.DataFrame(100 * np.cumprod(1 + returns, axis=0), schema=["A", "B"])
    if index is not None:
        prices = prices.with_columns(pl.Series("date", index))
    position = prices.with_columns(A=pl.int_range(pl.len()) % 3 + 1.0, B=pl.lit(1.0))
    return Portfolio.from_position(prices=prices, position=position, aum=1e4, cost_model=CostModel.per_unit(0.01))


@pytest.fixture(scope="module")
def dated() -> Portfolio:
    """Return the portfolio with dates."""
    return _portfolio([date(2024, 1, 1) + timedelta(days=i) for i in range(ROWS)])


@pytest.mark.parametrize("index", [None, list(range(ROWS))], ids=["no index", "row numbers"])
@pytest.mark.parametrize("name", CHARTS)
def test_portfolio_charts(dated: Portfolio, name: str, index: list[int] | None) -> None:
    """The lines are those of the dated portfolio, over a plain axis."""
    portfolio = _portfolio(index)
    figure, expected = getattr(portfolio.plots, name)(), getattr(dated.plots, name)()
    assert len(figure.data) == len(expected.data)
    for trace, other in zip(figure.data, expected.data, strict=True):
        assert trace.name == other.name
        np.testing.assert_array_equal(trace.y, other.y)
        assert trace.x is None if index is None else list(trace.x) == index
    assert expected.layout.xaxis.type == "date"
    assert figure.layout.xaxis.type is None
    assert not figure.layout.xaxis.rangeselector.buttons
    assert getattr(portfolio.plots, name)(backend="matplotlib").axes


def test_monthly_needs_dates() -> None:
    """Months cannot be derived from row numbers."""
    portfolio = _portfolio(None)
    with pytest.raises(DatesRequiredError, match="monthly needs dates"):
        _ = portfolio.monthly
    with pytest.raises(DatesRequiredError):
        portfolio.plots.monthly_returns_heatmap()


def test_report_contains_the_snapshot() -> None:
    """The report shows the snapshot also without dates."""
    assert "Net-of-Cost NAV" in _portfolio(None).report.to_html()


def test_data_charts_have_no_date_axis() -> None:
    """Row numbers are neither moments in 1970 nor months in the tooltip."""
    returns = np.random.default_rng(0).normal(0.001, 0.01, ROWS)
    plots = Data.from_returns(pl.DataFrame({"row": range(ROWS), "A": returns}), date_col="row").plots
    for figure in (plots.returns(), plots.drawdown(), plots.daily_returns()):
        assert figure.layout.xaxis.type is None
        assert "%b" not in (figure.data[0].hovertemplate or "")
    assert plots.returns().data[0].hovertemplate.startswith("<b>%{x}</b>")
