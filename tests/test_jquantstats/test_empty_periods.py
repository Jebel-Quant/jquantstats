"""Periods without returns stay empty when returns are aggregated (issue #1179)."""

from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from jquantstats import Data

DATES = [date(2023, 1, 2), date(2023, 1, 30), date(2023, 2, 1), date(2023, 2, 27), date(2023, 3, 1)]
LAST = [date(2023, 1, 30), date(2023, 2, 27), date(2023, 3, 1)]


@pytest.fixture
def data() -> Data:
    """Return an asset A with all returns, and B, which starts in late February and ends then."""
    a = [0.1, 0.1, 0.0, 0.0, -0.1]
    b = pl.Series([None, None, None, 0.2, None], dtype=pl.Float64)
    frame = pl.DataFrame({"date": DATES, "A": a, "B": b})
    return Data.from_returns(frame, benchmark=frame.select("date", M="B"))


@pytest.mark.parametrize(("compounded", "january"), [(True, 0.21), (False, 0.2)])
def test_group_returns(data: Data, compounded: bool, january: float) -> None:
    """An asset has no return in a month without data, while a flat month has 0%."""
    monthly = data.utils.group_returns(compounded=compounded)
    assert monthly["date"].to_list() == LAST
    assert monthly["A"].to_list() == pytest.approx([january, 0.0, -0.1])
    assert monthly["B"].to_list() == [None, pytest.approx(0.2), None]


def test_resample(data: Data) -> None:
    """The returns and the benchmark follow the same rule."""
    monthly = data.resample("1mo")
    assert monthly.index["date"].to_list() == LAST
    assert monthly.returns["B"].to_list() == [None, pytest.approx(0.2), None]
    assert monthly.benchmark is not None
    assert monthly.benchmark["M"].to_list() == [None, pytest.approx(0.2), None]


def test_empty_periods_do_not_count(data: Data) -> None:
    """Statistics of the aggregated data only see real returns."""
    assert data.resample("1mo").stats.avg_return()["B"] == pytest.approx(0.2)


@pytest.mark.parametrize("period", ["1w", "1mo", "1q", "1y"])
def test_both_methods_agree(period: str) -> None:
    """`group_returns` and `resample` give the same table over three years."""
    dates = pl.date_range(date(2022, 11, 15), date(2024, 2, 10), "3d", eager=True)
    late = pl.select(pl.when(dates > date(2023, 4, 5)).then(0.01)).to_series()
    data = Data.from_returns(pl.DataFrame({"date": dates, "A": 0.002, "B": late}))
    resampled = data.resample(period)
    assert data.utils.group_returns(period).equals(resampled.index.hstack(resampled.returns))
