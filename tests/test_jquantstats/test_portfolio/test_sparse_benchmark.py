"""Benchmark weights may skip dates; the benchmark then keeps its units."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import polars as pl
import polars.testing as pt
import pytest

from jquantstats import Portfolio

GROUPS = {"A": "x", "B": "x", "C": "y"}
EFFECTS = ["allocation", "selection", "interaction"]
ROWS = 30
DAYS = pl.date_range(date(2024, 1, 1), date(2024, 1, ROWS), eager=True)


def _prices() -> pl.DataFrame:
    """Random prices, of which B starts late and C is delisted."""
    paths = 100.0 * np.cumprod(1.0 + np.random.default_rng(3).normal(0.0, 0.02, (ROWS, 3)), axis=0)
    row = pl.int_range(ROWS)
    return pl.DataFrame({"date": DAYS, "A": paths[:, 0], "B": paths[:, 1], "C": paths[:, 2]}).with_columns(
        pl.when(row >= 4).then("B").alias("B"), pl.when(row < 25).then("C").alias("C")
    )


PRICES = _prices()
WEIGHTS = pl.DataFrame(
    {"date": [DAYS[2], DAYS[10], DAYS[18]], "A": [0.5, 0.2, 0.6], "B": [0.3, 0.4, 0.0], "C": [0.2, 0.3, 0.4]}
)


def _portfolio() -> Portfolio:
    """A portfolio that holds something else than the benchmark."""
    units = pl.DataFrame({"date": DAYS[:1], "A": [3.0], "B": [2.0], "C": [1.0]})
    return Portfolio.from_position(PRICES, units, aum=1000.0)


def test_a_portfolio_has_no_active_return_against_its_own_weights() -> None:
    """Both read the skipped dates in the same way."""
    portfolio = Portfolio.from_weights(PRICES, WEIGHTS, aum=1000.0)
    result = portfolio.group_attribution(GROUPS, WEIGHTS)
    for effect in EFFECTS:
        assert result[effect].to_list() == pytest.approx([0.0] * result.height, abs=1e-12)
    assert result["benchmark_contribution"].to_list() == pytest.approx(result["contribution"].to_list())
    assert result["benchmark_contribution"].abs().max() > 0.001


def test_equals_the_full_table_of_drifted_weights() -> None:
    """Giving the drifted weights on every date changes nothing."""
    drifted = Portfolio.from_weights(PRICES, WEIGHTS, aum=1.0).weights
    portfolio = _portfolio()
    for method in (portfolio.group_attribution, portfolio.group_attribution_summary):
        pt.assert_frame_equal(method(GROUPS, WEIGHTS), method(GROUPS, drifted))


def test_drift_by_hand() -> None:
    """A doubles, so that half of the benchmark becomes two thirds of it."""
    prices = pl.DataFrame({"date": DAYS[:3], "A": [100.0, 200.0, 200.0], "B": [50.0, 50.0, 100.0]})
    portfolio = Portfolio.from_position(prices, pl.DataFrame({"date": DAYS[:1], "A": [1.0], "B": [1.0]}), aum=1000.0)
    weights = pl.DataFrame({"date": DAYS[:1], "A": [0.5], "B": [0.5]})
    result = portfolio.group_attribution({"A": "a", "B": "b"}, weights)
    held = {group: result.filter(group=group)["benchmark_weight"].to_list() for group in ("a", "b", "cash")}
    assert held["a"] == pytest.approx([0.0, 1 / 2, 2 / 3])
    assert held["b"] == pytest.approx([0.0, 1 / 2, 1 / 3])
    assert held["cash"] == pytest.approx([1.0, 0.0, 0.0])
    # On the last row B doubles, which a daily rebalanced benchmark would gain 1/2 from.
    assert result.filter(group="b")["benchmark_contribution"][-1] == pytest.approx(1 / 3)


@pytest.mark.parametrize("empty", [None, math.nan])
def test_an_empty_weight_or_a_missing_asset_is_zero(empty: float | None) -> None:
    """This is the same with and without skipped dates."""
    portfolio = _portfolio()
    zero = WEIGHTS.with_columns(pl.lit(0.0).alias("C"))
    expected = portfolio.group_attribution(GROUPS, zero)
    for weights in (WEIGHTS.drop("C"), WEIGHTS.with_columns(pl.lit(empty, dtype=pl.Float64).alias("C"))):
        pt.assert_frame_equal(portfolio.group_attribution(GROUPS, weights), expected)
