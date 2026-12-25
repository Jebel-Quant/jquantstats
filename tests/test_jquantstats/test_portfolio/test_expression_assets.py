"""A position expression must cover every asset of the prices."""

from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from jquantstats import Portfolio
from jquantstats.exceptions import AssetMismatchError

PRICES = pl.DataFrame(
    {"date": [date(2024, 1, day) for day in (1, 2, 3)], "A": [100.0, 110.0, 105.0], "B": [50.0, 51.0, 52.0]}
)
CONSTRUCTORS = {
    "cash_position": Portfolio.from_cash_position,
    "position": Portfolio.from_position,
    "risk_position": Portfolio.from_risk_position,
    "weights": Portfolio.from_weights,
}
every_constructor = pytest.mark.parametrize("name", CONSTRUCTORS)


@every_constructor
@pytest.mark.parametrize("expr", [pl.lit(0.1).alias("A"), pl.col("A") * 2], ids=["literal", "column"])
def test_an_asset_that_is_left_out_raises(name: str, expr: pl.Expr) -> None:
    """Otherwise the prices of B would be used as its positions."""
    with pytest.raises(AssetMismatchError, match=rf"{name} has no numeric column for \['B'\]"):
        CONSTRUCTORS[name](PRICES, expr, aum=1e4)


@every_constructor
@pytest.mark.parametrize("columns", [pl.col("A", "B"), pl.exclude("date"), pl.col(pl.Float64)])
def test_an_expression_for_every_asset_works(name: str, columns: pl.Expr) -> None:
    """The date column does not have to be covered."""
    portfolio = CONSTRUCTORS[name](PRICES, columns * 0 + 0.1, aum=1e4)
    expected = CONSTRUCTORS[name](PRICES, PRICES.with_columns(A=0.1, B=0.1), aum=1e4)
    assert portfolio.cashposition.equals(expected.cashposition)
