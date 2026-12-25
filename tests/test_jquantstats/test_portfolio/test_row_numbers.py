"""Row numbers in the date column are an index and not an asset (issue #1143)."""

from __future__ import annotations

from collections.abc import Callable

import polars as pl
import polars.testing as pt
import pytest

from jquantstats import Portfolio
from jquantstats.exceptions import MissingDateColumnError

PRICES = pl.DataFrame({"A": [100.0, 110.0, 105.0, 120.0, 118.0], "B": [50.0, 51.0, 52.0, 50.0, 53.0]})
POSITIONS = pl.DataFrame({"A": [1000.0, 1200.0, 900.0, 1000.0, 1000.0], "B": [500.0] * 5})
WEIGHTS = pl.DataFrame({"A": [0.5, None, 0.2, None, None], "B": [0.5, None, 0.8, None, None]})

BUILDERS: dict[str, Callable[[Callable[[pl.DataFrame], pl.DataFrame]], Portfolio]] = {
    "direct": lambda f: Portfolio(prices=f(PRICES), cashposition=f(POSITIONS), aum=1e4, cost_per_unit=0.01),
    "cash": lambda f: Portfolio.from_cash_position(prices=f(PRICES), cash_position=f(POSITIONS), aum=1e4),
    "position": lambda f: Portfolio.from_position(prices=f(PRICES), position=f(POSITIONS), aum=1e5),
    "risk": lambda f: Portfolio.from_risk_position(prices=f(PRICES), risk_position=f(POSITIONS), aum=1e5, vola=2),
    "weights": lambda f: Portfolio.from_weights(prices=f(PRICES), weights=f(WEIGHTS), aum=1e4, cost_bps=5.0),
}


def _numbered(name: str, start: int = 0) -> Callable[[pl.DataFrame], pl.DataFrame]:
    """Return a function that adds row numbers in a column called *name*."""
    return lambda frame: frame.with_row_index(name, offset=start)


@pytest.mark.parametrize("name", ["date", "Date", "DATE"])
@pytest.mark.parametrize("build", BUILDERS.values(), ids=BUILDERS.keys())
def test_row_numbers_do_not_change_any_result(build: Callable[..., Portfolio], name: str) -> None:
    """Everything is as without the column, apart from the column itself."""
    plain = build(lambda frame: frame)
    numbered = build(_numbered(name))
    assert numbered.assets == ["A", "B"]
    for attribute in (
        "profits",
        "profit",
        "nav_accumulated",
        "nav_compounded",
        "returns",
        "drawdown",
        "position_delta_costs",
        "net_cost_nav",
        "units",
        "trades_units",
        "trades_currency",
        "weights",
        "investment_ratio",
        "turnover",
        "turnover_weekly",
        "tilt_timing_decomp",
    ):
        actual = getattr(numbered, attribute)
        assert actual["date"].to_list() == list(range(5)), attribute
        pt.assert_frame_equal(actual.drop("date"), getattr(plain, attribute))
    assert numbered.stats.sharpe() == plain.stats.sharpe()
    assert numbered.lag(1).stats.sharpe() == plain.lag(1).stats.sharpe()
    assert numbered.smoothed_holding(1).stats.sharpe() == plain.smoothed_holding(1).stats.sharpe()
    pt.assert_frame_equal(numbered.truncate(1, 3).profits.drop("date"), plain.truncate(1, 3).profits)
    pt.assert_frame_equal(numbered.correlation(numbered.prices), plain.correlation(plain.prices))
    groups = {"A": "x", "B": "y"}
    pt.assert_frame_equal(numbered.group_attribution(groups).drop("date"), plain.group_attribution(groups))


def test_monthly_needs_real_dates() -> None:
    """Row numbers have no months."""
    with pytest.raises(MissingDateColumnError):
        _ = BUILDERS["direct"](_numbered("date")).monthly


def test_other_whole_number_columns_are_assets() -> None:
    """Only the name date marks row numbers; any other name could be an asset."""
    assert BUILDERS["direct"](_numbered("index", start=1)).assets == ["index", "A", "B"]


def test_correlation_uses_the_changes_of_whole_number_prices() -> None:
    """Whole-number prices are converted to returns like any other."""
    portfolio = BUILDERS["direct"](lambda frame: frame)
    whole = PRICES.with_columns(pl.all().cast(pl.Int64))
    pt.assert_frame_equal(portfolio.correlation(whole), portfolio.correlation(PRICES))
