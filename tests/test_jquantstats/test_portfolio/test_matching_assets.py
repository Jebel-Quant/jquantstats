"""Prices and positions must have the same assets (issue #1147)."""

from __future__ import annotations

from collections.abc import Callable

import polars as pl
import pytest

from jquantstats import Portfolio
from jquantstats.exceptions import AssetMismatchError

PRICES = pl.DataFrame({"A": [100.0, 110.0, 105.0, 120.0, 118.0], "B": [50.0, 51.0, 52.0, 50.0, 53.0]})
POSITIONS = pl.DataFrame({"A": [1000.0] * 5, "B": [500.0] * 5})

BUILDERS: dict[str, tuple[str, Callable[[pl.DataFrame, pl.DataFrame], Portfolio]]] = {
    "direct": ("cashposition", lambda p, f: Portfolio(prices=p, cashposition=f, aum=1e4)),
    "cash": ("cashposition", lambda p, f: Portfolio.from_cash_position(prices=p, cash_position=f, aum=1e4)),
    "position": ("position", lambda p, f: Portfolio.from_position(prices=p, position=f, aum=1e6)),
    "risk": ("risk_position", lambda p, f: Portfolio.from_risk_position(prices=p, risk_position=f, aum=1e6, vola=2)),
}


@pytest.mark.parametrize(("frame_name", "build"), BUILDERS.values(), ids=BUILDERS.keys())
@pytest.mark.parametrize(
    ("prices", "positions", "without_position", "without_price"),
    [
        (PRICES, POSITIONS.with_columns(Z=1.0), [], ["Z"]),
        (PRICES, POSITIONS.drop("B"), ["B"], []),
        (PRICES, POSITIONS.rename({"B": "b"}), ["B"], ["b"]),
        (PRICES.with_columns(pl.col("A").cast(pl.String)), POSITIONS, [], ["A"]),
        (PRICES, POSITIONS.with_columns(pl.col("A").cast(pl.String)), ["A"], []),
    ],
    ids=["no price", "no position", "misspelled", "text price", "text position"],
)
def test_mismatch_names_the_columns(
    frame_name: str,
    build: Callable[..., Portfolio],
    prices: pl.DataFrame,
    positions: pl.DataFrame,
    without_position: list[str],
    without_price: list[str],
) -> None:
    """Every constructor reports the columns when the portfolio is built."""
    with pytest.raises(AssetMismatchError, match=f"^{frame_name} and prices must have the same assets") as caught:
        build(prices, positions)
    assert caught.value.without_position == without_position
    assert caught.value.without_price == without_price
    for name in (*without_position, *without_price):
        assert repr(name) in str(caught.value)


@pytest.mark.parametrize("build", [b for _, b in BUILDERS.values()], ids=BUILDERS.keys())
def test_accepts_labels_and_row_numbers(build: Callable[..., Portfolio]) -> None:
    """Text in one or both frames is not an asset, and nor is a date column."""
    expected = build(PRICES, POSITIONS).profit["profit"]
    labels = pl.lit("x").alias("label")
    for prices, positions in (
        (PRICES.with_columns(labels), POSITIONS),
        (PRICES, POSITIONS.with_columns(labels)),
        (PRICES.with_columns(labels), POSITIONS.with_columns(labels)),
        (PRICES, POSITIONS.select("B", "A")),
        (PRICES, POSITIONS.with_row_index("date", offset=1)),
    ):
        assert build(prices, positions).profit["profit"].to_list() == pytest.approx(expected.to_list())


def test_accepts_a_column_without_any_value() -> None:
    """Polars gives such a column no type; the asset is not held or has no prices."""
    empty = pl.lit(None).alias("B")
    only_a = Portfolio(prices=PRICES.select("A"), cashposition=POSITIONS.select("A"), aum=1e4).profit["profit"]
    for prices, positions in ((PRICES, POSITIONS.with_columns(empty)), (PRICES.with_columns(empty), POSITIONS)):
        portfolio = Portfolio(prices=prices, cashposition=positions, aum=1e4)
        assert portfolio.profit["profit"].to_list() == pytest.approx(only_a.to_list())
