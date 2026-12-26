"""Statistics are refused once a portfolio has lost its whole capital (issue #1114)."""

from __future__ import annotations

import math
from datetime import date, timedelta

import polars as pl
import pytest

from jquantstats import Portfolio
from jquantstats.exceptions import CapitalLostError

FALLING = [100.0, 90.0, 80.0, 70.0, 72.0, 71.0]
DATES = [date(2023, 1, 2) + timedelta(days=i) for i in range(len(FALLING))]


def _portfolio(position: float, *, compounding: bool = False, dated: bool = True) -> Portfolio:
    """Hold a constant cash position in a falling asset, on a capital of one million."""
    index = {"date": DATES} if dated else {}
    return Portfolio(
        prices=pl.DataFrame({**index, "A": FALLING}),
        cashposition=pl.DataFrame({**index, "A": [position] * len(FALLING)}),
        aum=1e6,
        compounding=compounding,
    )


@pytest.mark.parametrize("position", [6e6, 1e9])
@pytest.mark.parametrize("compounding", [False, True])
def test_statistics_raise_and_the_nav_stays_available(position: float, compounding: bool) -> None:
    """Both a moderate and an extreme loss give one clear error, never a number."""
    pf = _portfolio(position, compounding=compounding)
    assert pf.nav_accumulated["NAV_accumulated"].min() < 0
    assert pf.drawdown["drawdown_pct"].max() > 1
    first = pf.nav_accumulated.filter(pl.col("NAV_accumulated") <= 0)["date"][0]
    for request in (
        lambda: pf.stats,
        lambda: pf.data,
        lambda: pf.report.to_html(),
        lambda: pf.utils.to_prices(),
        lambda: pf.trading_cost_impact(max_bps=2),
        lambda: pf.plots.lead_lag_ir_plot(start=1, end=2),
    ):
        with pytest.raises(CapitalLostError, match="whole capital") as caught:
            request()
        assert caught.value.when == first


def test_an_undated_portfolio_reports_the_row() -> None:
    """Without dates the error names the row number."""
    with pytest.raises(CapitalLostError) as caught:
        _ = _portfolio(6e6, dated=False).stats
    assert caught.value.when == 2


def test_losing_exactly_the_capital_counts() -> None:
    """A NAV of zero is as undefined as a negative one, rounding included."""
    pf = _portfolio(1e6)
    exact = pl.DataFrame({"date": DATES[:5], "returns": [-0.1, -0.2, -0.3, -0.4, 0.5]})
    with pytest.raises(CapitalLostError):
        pf.as_data(exact)


def test_a_heavy_loss_that_leaves_capital_still_has_statistics() -> None:
    """Only a complete loss is refused."""
    assert math.isfinite(_portfolio(2.8e6).stats.max_drawdown()["returns"])


def test_costs_can_use_up_the_capital() -> None:
    """The check covers derived returns, not only the portfolio's own."""
    pf = _portfolio(2.8e6)
    net = pf.returns.with_columns(pl.col("returns") - 0.05)
    with pytest.raises(CapitalLostError):
        pf.as_data(net)


def test_lead_lag_chart_leaves_a_gap_for_a_lag_that_loses_the_capital() -> None:
    """A delay that ruins the strategy does not hide the other lags."""
    prices = pl.DataFrame({"date": DATES, "A": [100.0, 100.0, 50.0, 51.0, 50.0, 51.0]})
    # The position is closed just before the crash; trading a day late holds it through.
    position = pl.DataFrame({"date": DATES, "A": [3e6, 0.0, 1e5, 1e5, 2e5, 1e5]})
    pf = Portfolio(prices=prices, cashposition=position, aum=1e6)
    bars = pf.plots.lead_lag_ir_plot(start=0, end=1).data[0]
    assert math.isfinite(bars.y[0])
    assert math.isnan(bars.y[1])
