"""Correlations use only the days on which both series have a return."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from jquantstats import Portfolio

ROWS = 60
RETURNS = np.random.default_rng(0).normal(0.0, 0.02, (ROWS, 2))
A, B = (100.0 * np.exp(np.cumsum(RETURNS[:, i])) for i in range(2))


def _frame(b: np.ndarray, start: int = 0, end: int = ROWS, missing: float | None = None) -> pl.DataFrame:
    """Prices of A on all days, and of B from *start* to before *end*."""
    values = [float(price) if start <= row < end else missing for row, price in enumerate(b)]
    return pl.DataFrame({"A": A, "B": pl.Series(values, dtype=pl.Float64)})


def _portfolio(prices: pl.DataFrame) -> Portfolio:
    """Hold one unit of each asset."""
    return Portfolio.from_position(prices, pl.DataFrame({"A": [1.0] * ROWS, "B": [1.0] * ROWS}), aum=1e4)


@pytest.mark.parametrize("missing", [None, math.nan])
@pytest.mark.parametrize(("start", "end"), [(0, ROWS), (30, ROWS), (0, 30), (20, 40)])
def test_identical_returns_are_fully_correlated(start: int, end: int, missing: float | None) -> None:
    """The days on which B does not exist say nothing about it."""
    prices = _frame(2.0 * A, start, end, missing)
    assert _portfolio(prices).correlation(prices)["B"][0] == pytest.approx(1.0)


def test_matches_numpy_on_the_common_days() -> None:
    """B exists on rows 20 to 49, so its returns start on row 21."""
    prices = _frame(B, 20, 50)
    portfolio = _portfolio(prices)
    matrix = portfolio.correlation(prices, name="P")
    returns_a, returns_b = (np.diff(price) / price[:-1] for price in (A, B))
    profit = portfolio.profit["profit"].to_numpy()

    def expected(left: np.ndarray, right: np.ndarray) -> float:
        """Correlation according to numpy."""
        return float(np.corrcoef(left, right)[0, 1])

    assert matrix.columns == ["A", "B", "P"]
    assert matrix["A"].to_list() == pytest.approx(
        [1.0, expected(returns_a[20:49], returns_b[20:49]), expected(returns_a, profit[1:])]
    )
    assert matrix["B"][2] == pytest.approx(expected(returns_b[20:49], profit[21:50]))
    assert np.allclose(matrix.to_numpy(), matrix.to_numpy().T)


def test_a_gap_has_no_return_on_either_side() -> None:
    """Both changes that need the missing price are left out."""
    whole = _frame(2.0 * A)
    gap = whole.with_columns(pl.when(pl.int_range(ROWS) != 30).then("B").alias("B"))
    assert _portfolio(whole).correlation(gap)["B"][0] == pytest.approx(1.0)


def test_too_few_common_days_give_nan() -> None:
    """One asset ends before the other starts."""
    prices = pl.DataFrame({"A": [100.0, 101.0, 99.0, None, None, None], "B": [None, None, None, 50.0, 52.0, 51.0]})
    portfolio = Portfolio.from_position(prices, pl.DataFrame({"A": [1.0] * 6, "B": [1.0] * 6}), aum=1e3)
    assert math.isnan(portfolio.correlation(prices)["B"][0])


def test_heatmap_shows_the_same_matrix() -> None:
    """The chart is drawn from the correlations."""
    prices = _frame(2.0 * A, start=30)
    portfolio = _portfolio(prices)
    shown = np.array(portfolio.plots.correlation_heatmap().data[0].z, dtype=float)
    np.testing.assert_allclose(shown, portfolio.correlation(prices).to_numpy())
