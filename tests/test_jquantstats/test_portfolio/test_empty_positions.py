"""Empty positions count as zero in tilt, timing and smoothed_holding (issue #1164)."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from jquantstats import Portfolio

EMPTY = pytest.mark.parametrize("empty", [0.0, None, math.nan])


def _portfolio(prices: dict[str, list[float | None]], positions: dict[str, list[float | None]]) -> Portfolio:
    """Return a portfolio without dates and an aum of 1000."""
    return Portfolio(
        prices=pl.DataFrame(prices, schema=dict.fromkeys(prices, pl.Float64)),
        cashposition=pl.DataFrame(positions, schema=dict.fromkeys(positions, pl.Float64), strict=False),
        aum=1000.0,
    )


@EMPTY
def test_tilt_and_timing(empty: float | None) -> None:
    """The average covers the days on which nothing is held."""
    portfolio = _portfolio({"A": [100.0 * 1.01**i for i in range(6)]}, {"A": [empty] * 3 + [500.0] * 3})
    assert portfolio.tilt.cashposition["A"].to_list() == [250.0] * 6
    assert portfolio.timing.cashposition["A"].to_list() == [-250.0] * 3 + [250.0] * 3
    last = portfolio.tilt_timing_decomp.row(-1, named=True)
    assert [last[c] - 1000.0 for c in ("portfolio", "tilt", "timing")] == pytest.approx([10.0, 12.5, -2.5])


@EMPTY
def test_smoothed_holding(empty: float | None) -> None:
    """An exit is spread over the window."""
    portfolio = _portfolio({"A": [100.0] * 7}, {"A": [empty] + [300.0] * 3 + [empty] * 3})
    assert portfolio.smoothed_holding(2).cashposition["A"].to_list() == pytest.approx(
        [0.0, 150.0, 200.0, 300.0, 200.0, 100.0, 0.0]
    )


def test_days_without_a_price_are_left_out() -> None:
    """An asset that starts later, and one that stops, are averaged over their own days."""
    portfolio = _portfolio(
        {"late": [None, None, 10.0, 11.0], "early": [10.0, 11.0, None, None]},
        {"late": [None, None, 100.0, 300.0], "early": [400.0, None, None, None]},
    )
    assert portfolio.tilt.cashposition.to_dict(as_series=False) == {
        "late": [None, None, 200.0, 200.0],
        "early": [200.0, 200.0, None, None],
    }
    # The units are averaged: 10 and 300 / 11 for the first asset, 40 and 0 for the second.
    smoothed = portfolio.smoothed_holding(1).cashposition
    assert smoothed["late"].to_list() == pytest.approx([None, None, 100.0, 205.0])
    assert smoothed["early"].to_list() == pytest.approx([400.0, 220.0, None, None])


def test_asset_that_is_never_held() -> None:
    """It may have gaps in its prices."""
    portfolio = _portfolio({"A": [10.0, 11.0, 12.0], "B": [5.0, None, 6.0]}, {"A": [1.0] * 3, "B": [None] * 3})
    for derived in (portfolio.tilt, portfolio.timing, portfolio.smoothed_holding(1)):
        assert derived.profits["B"].to_list() == [0.0] * 3


def test_tilt_and_timing_add_up() -> None:
    """They do on every row, for assets that start, stop and are held at times."""
    rng = np.random.default_rng(5)
    prices = pl.DataFrame(100.0 * np.cumprod(1.0 + rng.normal(0, 0.02, (60, 3)), axis=0), schema=["A", "B", "C"])
    positions = pl.DataFrame(rng.normal(0, 300, (60, 3)), schema=["A", "B", "C"])
    row = pl.int_range(pl.len())
    outside = {"A": row < 0, "B": row < 20, "C": row >= 45}
    prices = prices.with_columns(pl.when(~gone).then(pl.col(a)).alias(a) for a, gone in outside.items())
    held = pl.Series(rng.random(60) < 0.7)
    positions = positions.with_columns(pl.when(held & ~gone).then(pl.col(a)).alias(a) for a, gone in outside.items())
    portfolio = Portfolio(prices=prices, cashposition=positions, aum=1000.0)
    parts = portfolio.tilt.profit["profit"] + portfolio.timing.profit["profit"]
    assert portfolio.profit["profit"].abs().max() > 1.0
    assert parts.to_list() == pytest.approx(portfolio.profit["profit"].to_list())


def test_whole_numbers() -> None:
    """Integer positions are averaged like any other."""
    frame = pl.DataFrame({"A": [100, 101, 102]})
    portfolio = Portfolio(prices=frame, cashposition=pl.DataFrame({"A": [1, 2, 6]}), aum=1000.0)
    assert portfolio.tilt.cashposition["A"].to_list() == [3.0] * 3
