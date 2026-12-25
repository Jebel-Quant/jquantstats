"""Errors name the actual problem (issue #1129)."""

from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from jquantstats import Data
from jquantstats.exceptions import DuplicateDateError, NoBenchmarkError

DATES = [date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 3)]
REPEATED = [date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 2)]


def _frame(dates: list[date], name: str) -> pl.DataFrame:
    """Return three returns with the given dates."""
    return pl.DataFrame({"date": dates, name: [0.01, -0.02, 0.03]})


def test_greeks_without_a_benchmark() -> None:
    """greeks() raises the same error as the other benchmark statistics."""
    with pytest.raises(NoBenchmarkError):
        Data.from_returns(returns=_frame(DATES, "A")).stats.greeks()


@pytest.mark.parametrize("name", ["returns", "benchmark", "rf"])
def test_duplicate_dates_are_named(name: str) -> None:
    """The error names the frame and the repeated date."""
    frames = {"returns": _frame(DATES, "A"), name: _frame(REPEATED, "X")}
    with pytest.raises(DuplicateDateError, match=rf"{name!r} contains 2024-01-02 more than once") as caught:
        Data.from_returns(**frames)
    assert (caught.value.frame_name, caught.value.column, caught.value.value) == (name, "date", REPEATED[1])


def test_duplicate_dates_in_prices() -> None:
    """Prices are checked as well."""
    with pytest.raises(DuplicateDateError):
        Data.from_prices(prices=pl.DataFrame({"date": [*REPEATED, date(2024, 1, 3)], "A": [1.0, 2.0, 3.0, 4.0]}))


def test_a_duplicate_removed_with_the_nulls_is_accepted() -> None:
    """Dropping nulls comes first, so a repeated date without a value does no harm."""
    returns = pl.DataFrame({"date": REPEATED, "A": [0.01, None, 0.03]})
    assert Data.from_returns(returns=returns, null_strategy="drop").returns.height == 2
