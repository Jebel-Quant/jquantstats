"""Data.from_prices keeps the move across a missing price (issue #1144)."""

from __future__ import annotations

import math
from datetime import date, timedelta

import polars as pl
import pytest

from jquantstats import Data
from jquantstats.exceptions import NullsInReturnsError, UnusablePriceError

DATES = [date(2024, 1, 1) + timedelta(days=i) for i in range(5)]
GAP = [100.0, None, 105.0, 120.0, 118.0]
FULL = [100.0, 104.0, 102.0, 101.0, 107.0]


def _prices(**columns: list[float | None]) -> pl.DataFrame:
    """Return prices with a date column."""
    return pl.DataFrame({"date": DATES, **columns})


def test_total_return_includes_the_gap() -> None:
    """The asset with the gap and the one without have the right total return."""
    data = Data.from_prices(_prices(A=GAP, B=FULL), null_strategy="drop")
    assert data.stats.comp() == pytest.approx({"A": 0.18, "B": 0.07})


@pytest.mark.parametrize(("asset", "market"), [(GAP, FULL), (FULL, GAP), (GAP, [100.0, 104.0, None, 101.0, 107.0])])
def test_benchmark_and_assets_cover_the_same_periods(asset: list[float | None], market: list[float | None]) -> None:
    """A gap on one side does not lose a return on the other."""
    data = Data.from_prices(_prices(A=asset), benchmark=_prices(M=market), null_strategy="drop")
    assert data.stats.comp() == pytest.approx({"A": asset[-1] / 100.0 - 1.0, "M": market[-1] / 100.0 - 1.0})


@pytest.mark.parametrize("strategy", ["forward_fill", "interpolate"])
def test_other_strategies_are_rejected(strategy: str) -> None:
    """The error points to max_gap, whether or not a price is missing."""
    for prices in (GAP, FULL):
        with pytest.raises(ValueError, match="pass max_gap"):
            Data.from_prices(_prices(A=prices), null_strategy=strategy)


def test_missing_prices_stay_missing_by_default() -> None:
    """Without a strategy the returns next to the gap are missing."""
    assert Data.from_prices(_prices(A=GAP)).returns["A"].to_list()[:2] == [None, None]


@pytest.mark.parametrize("frame", ["prices", "benchmark"])
def test_raise_names_the_frame(frame: str) -> None:
    """The error says where the price is missing."""
    frames = {"prices": _prices(A=FULL), "benchmark": _prices(A=FULL), frame: _prices(A=GAP)}
    with pytest.raises(NullsInReturnsError, match=f"'{frame}'") as caught:
        Data.from_prices(**frames, null_strategy="raise")
    assert "forward_fill" not in str(caught.value)
    assert "max_gap" in str(caught.value)


@pytest.mark.parametrize("bad", [0.0, math.inf])
@pytest.mark.parametrize("strategy", [None, "raise", "drop"])
@pytest.mark.parametrize("frame", ["prices", "benchmark"])
def test_unusable_price_raises(frame: str, strategy: str | None, bad: float) -> None:
    """A zero or infinite price is named with its frame, asset and date."""
    frames = {
        "prices": _prices(A=FULL),
        "benchmark": _prices(A=FULL),
        frame: _prices(A=[100.0, 110.0, bad, 105.0, 120.0]),
    }
    with pytest.raises(UnusablePriceError, match=f"'A' in '{frame}' has a price of .* at 2024-01-03") as caught:
        Data.from_prices(**frames, null_strategy=strategy)
    assert (caught.value.asset, caught.value.when, caught.value.price) == ("A", DATES[2], bad)
