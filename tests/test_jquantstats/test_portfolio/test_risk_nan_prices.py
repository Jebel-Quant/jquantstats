"""A NaN price counts as missing in the volatility of from_risk_position (issue #1188)."""

from __future__ import annotations

import math

import polars as pl
import polars.testing as pt
import pytest

from jquantstats import Portfolio
from jquantstats.exceptions import UnpricedAssetError

PRICES = [100.0, 101.0, 103.0, 102.0, 110.0, 120.0, 118.0, 121.0]
MISSING = {"late start": [0, 1], "gap": [3], "early end": [6, 7]}


def _build(rows: list[int], value: float | None, vol_cap: float | None) -> Portfolio:
    """Hold one unit of risk in A, whose prices are *value* in *rows*, and in B."""
    prices = pl.DataFrame({"A": [value if i in rows else p for i, p in enumerate(PRICES)], "B": PRICES})
    risk = pl.DataFrame({"A": [0.0 if i in rows else 1.0 for i in range(len(PRICES))], "B": [1.0] * len(PRICES)})
    return Portfolio.from_risk_position(prices=prices, risk_position=risk, aum=1e4, vola=2, vol_cap=vol_cap)


@pytest.mark.parametrize("rows", MISSING.values(), ids=MISSING.keys())
@pytest.mark.parametrize("vol_cap", [None, 0.02])
def test_nan_prices_give_the_same_positions_as_null(rows: list[int], vol_cap: float | None) -> None:
    """The volatility continues after the missing price."""
    with_nan, with_null = _build(rows, math.nan, vol_cap), _build(rows, None, vol_cap)
    pt.assert_frame_equal(with_nan.cashposition, with_null.cashposition)
    assert with_nan.cashposition["A"].is_finite().sum() >= 3


@pytest.mark.parametrize("name", ["late start", "early end"])
@pytest.mark.parametrize("vol_cap", [None, 0.02])
def test_nan_prices_give_the_same_nav_as_null(name: str, vol_cap: float | None) -> None:
    """An asset that starts late or ends early earns its profit."""
    with_nan, with_null = _build(MISSING[name], math.nan, vol_cap), _build(MISSING[name], None, vol_cap)
    pt.assert_frame_equal(with_nan.nav_accumulated, with_null.nav_accumulated)
    assert with_nan.profits["A"].abs().sum() > 0


@pytest.mark.parametrize("value", [None, math.nan])
def test_holding_over_a_gap_still_raises(value: float | None) -> None:
    """The profit across a gap stays undefined for both."""
    with pytest.raises(UnpricedAssetError):
        _ = _build(MISSING["gap"], value, None).profit
