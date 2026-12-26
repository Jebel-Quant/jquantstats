"""Frequencies and missing returns in stats.compare() (issue #1167)."""

from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from jquantstats import Data

DATES = [date(2023, 12, 31), date(2024, 1, 1), date(2024, 2, 1), date(2024, 2, 2), date(2024, 4, 1)]


@pytest.fixture
def data() -> Data:
    """Return five returns, of which the asset and the benchmark miss one each."""
    asset = pl.DataFrame({"date": DATES, "A": [0.01, 0.02, None, 0.03, -0.01]})
    market = pl.DataFrame({"date": DATES, "M": [0.02, 0.02, 0.01, None, -0.02]})
    return Data.from_returns(asset, benchmark=market)


@pytest.mark.parametrize("aggregate", ["M", "Y", "A", "D", "me", ""])
def test_unknown_frequency(data: Data, aggregate: str) -> None:
    """The error lists the valid values, instead of returning daily rows."""
    with pytest.raises(ValueError, match=r"one of \['W', 'ME', 'QE', 'YE', 'weekly', .*\], got"):
        data.stats.compare(aggregate=aggregate)


@pytest.mark.parametrize(("aggregate", "rows"), [(None, 5), ("W", 4), ("ME", 4), ("QE", 3), ("YE", 2)])
def test_valid_frequencies(data: Data, aggregate: str | None, rows: int) -> None:
    """Each gives one row per period."""
    assert data.stats.compare(aggregate=aggregate)["A"].height == rows


def test_missing_returns_have_no_result(data: Data) -> None:
    """Neither side wins if one of them has no return."""
    assert data.stats.compare()["A"]["Won"].to_list() == ["-", "+", None, None, "+"]


def test_period_without_returns_has_no_result() -> None:
    """The same holds for a whole month."""
    asset = pl.DataFrame({"date": DATES, "A": [0.01, None, 0.02, 0.03, -0.01]})
    market = pl.DataFrame({"date": DATES, "M": [0.02, 0.02, 0.01, 0.01, None]})
    result = Data.from_returns(asset, benchmark=market).stats.compare(aggregate="ME")["A"]
    assert result["Won"].to_list() == ["-", None, "+", None]
