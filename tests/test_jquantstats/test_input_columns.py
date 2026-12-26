"""Clear errors for text columns and incomplete risk-free rates (issue #1157)."""

from __future__ import annotations

import math
from datetime import date, timedelta

import polars as pl
import pytest

from jquantstats import Data
from jquantstats.exceptions import BenchmarkAlignmentWarning, MissingRiskFreeRateError, NonNumericColumnError

DATES = [date(2024, 1, 1) + timedelta(days=i) for i in range(4)]
GOOD = pl.DataFrame({"date": DATES, "A": [1.0, 1.1, 1.2, 1.1]})
MARKET = GOOD.rename({"A": "M"})
LABEL = pl.lit("x").alias("label")
BUILD = {"returns": Data.from_returns, "prices": Data.from_prices}


@pytest.mark.parametrize("name", list(BUILD))
def test_text_column_is_named(name: str) -> None:
    """The error says which column of which frame is not numeric."""
    with pytest.raises(NonNumericColumnError, match=f"'label' of '{name}' has the type String") as caught:
        BUILD[name](GOOD.with_columns(LABEL))
    assert (caught.value.frame_name, caught.value.column, caught.value.dtype) == (name, "label", pl.String)


@pytest.mark.parametrize("name", list(BUILD))
def test_text_column_in_the_benchmark(name: str) -> None:
    """The benchmark is checked too."""
    with pytest.raises(NonNumericColumnError, match="'label' of 'benchmark'"):
        BUILD[name](GOOD, benchmark=MARKET.with_columns(LABEL))


@pytest.mark.parametrize("name", list(BUILD))
def test_text_rate(name: str) -> None:
    """So is the risk-free rate."""
    with pytest.raises(NonNumericColumnError, match="'rf' of 'rf'"):
        BUILD[name](GOOD, rf=GOOD.select("date", pl.lit("0.01").alias("rf")))


def test_empty_column_is_accepted() -> None:
    """A column without any value has no type."""
    assert Data.from_returns(GOOD.with_columns(pl.lit(None).alias("B"))).assets == ["A", "B"]


@pytest.mark.parametrize("name", list(BUILD))
@pytest.mark.parametrize(
    "rates",
    [
        pl.DataFrame({"date": DATES[:2], "rf": [0.0, 0.0]}),
        pl.DataFrame({"date": DATES, "rf": [0.0, 0.0, None, None]}),
        pl.DataFrame({"date": DATES, "rf": [0.0, 0.0, math.nan, math.nan]}),
    ],
)
def test_missing_rates(name: str, rates: pl.DataFrame) -> None:
    """The error names the first date without a rate."""
    with pytest.raises(MissingRiskFreeRateError, match=r"no rate for 2 date\(s\) .* 2024-01-03") as caught:
        BUILD[name](GOOD, rf=rates)
    assert (caught.value.when, caught.value.count) == (DATES[2], 2)


def test_more_rates_than_returns() -> None:
    """Rates for other dates do no harm."""
    rates = pl.DataFrame({"date": [date(2023, 12, 31), *DATES], "rf": [0.5, 0.1, 0.1, 0.1, 0.1]})
    data = Data.from_returns(GOOD, rf=rates, benchmark=MARKET)
    assert data.returns["A"].to_list() == pytest.approx([0.9, 1.0, 1.1, 1.0])
    assert data.benchmark["M"].to_list() == pytest.approx([0.9, 1.0, 1.1, 1.0])


def test_rates_are_needed_on_common_dates_only() -> None:
    """A date that the benchmark does not have needs no rate."""
    rates = pl.DataFrame({"date": DATES[1:], "rf": [0.1] * 3})
    with pytest.warns(BenchmarkAlignmentWarning):
        data = Data.from_returns(GOOD, rf=rates, benchmark=MARKET[1:])
    assert data.returns.height == 3
