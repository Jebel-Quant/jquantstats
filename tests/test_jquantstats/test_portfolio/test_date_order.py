"""Portfolio dates ascend, and benchmark weights share them (issue #1145)."""

from __future__ import annotations

from datetime import date, timedelta

import polars as pl
import polars.testing as pt
import pytest

from jquantstats import Portfolio
from jquantstats.exceptions import DateMismatchError, UnsortedDatesError

DATES = [date(2024, 1, 1) + timedelta(days=i) for i in range(5)]
PRICES = pl.DataFrame({"date": DATES, "A": [100.0, 110.0, 105.0, 120.0, 118.0], "B": [50.0, 51.0, 52.0, 50.0, 53.0]})
POSITIONS = pl.DataFrame({"date": DATES, "A": [1000.0] * 5, "B": [500.0] * 5})
WEIGHTS = pl.DataFrame({"date": DATES, "A": [1.0, 0.8, 0.6, 0.4, 0.2], "B": [0.0, 0.2, 0.4, 0.6, 0.8]})
GROUPS = {"A": "x", "B": "y"}


def test_descending_dates_raise_in_every_constructor() -> None:
    """The P&L would be computed backwards."""
    prices, frame = PRICES.reverse(), POSITIONS.reverse()
    for build in (
        lambda: Portfolio(prices=prices, cashposition=frame, aum=1e4),
        lambda: Portfolio.from_cash_position(prices=prices, cash_position=frame, aum=1e4),
        lambda: Portfolio.from_position(prices=prices, position=frame, aum=1e4),
        lambda: Portfolio.from_risk_position(prices=prices, risk_position=frame, aum=1e4, vola=2),
        lambda: Portfolio.from_weights(prices=prices, weights=WEIGHTS.reverse(), aum=1e4),
    ):
        with pytest.raises(UnsortedDatesError, match="got 2024-01-04 after 2024-01-05"):
            build()


def test_one_date_out_of_order_is_named() -> None:
    """The error names the first date that goes back."""
    order = pl.Series([0, 2, 1, 3, 4])
    with pytest.raises(UnsortedDatesError) as caught:
        Portfolio(prices=PRICES[order], cashposition=POSITIONS[order], aum=1e4)
    assert (caught.value.previous, caught.value.current) == (DATES[2], DATES[1])


@pytest.mark.parametrize(
    ("change", "error"),
    [(pl.col("date").reverse(), UnsortedDatesError), (pl.col("date").dt.offset_by("1y"), DateMismatchError)],
)
def test_benchmark_weights_with_other_dates_raise(change: pl.Expr, error: type[ValueError]) -> None:
    """Every date must be in the prices, and in ascending order."""
    portfolio = Portfolio(prices=PRICES, cashposition=POSITIONS, aum=1e4)
    with pytest.raises(error, match="benchmark_weights"):
        portfolio.group_attribution(GROUPS, benchmark_weights=WEIGHTS.with_columns(change))


def test_benchmark_weights_accept_matching_or_no_dates() -> None:
    """The name and the type of the date column do not matter, and it may be missing."""
    portfolio = Portfolio(prices=PRICES, cashposition=POSITIONS, aum=1e4)
    expected = portfolio.group_attribution(GROUPS, benchmark_weights=WEIGHTS)
    text = WEIGHTS.with_columns(pl.col("date").cast(pl.String)).rename({"date": "Day"})
    for weights in (WEIGHTS.drop("date"), WEIGHTS.rename({"date": "Day"}), text):
        pt.assert_frame_equal(portfolio.group_attribution(GROUPS, benchmark_weights=weights), expected)
