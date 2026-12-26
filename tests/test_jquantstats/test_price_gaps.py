"""max_gap fills short gaps in prices, and nothing is held without a price (issue #1144)."""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import date, timedelta

import polars as pl
import pytest

from jquantstats import Data, Portfolio
from jquantstats._price_gaps import _fill_short_gaps
from jquantstats.exceptions import (
    DateMismatchError,
    NullsInReturnsError,
    RowCountMismatchError,
    UnpricedAssetError,
)

GAP = [100.0, None, 110.0]
CONSTRUCTORS = [
    Portfolio.from_cash_position,
    Portfolio.from_position,
    Portfolio.from_risk_position,
    Portfolio.from_weights,
]


def _frame(*values: float | None, **columns: list[float | None]) -> pl.DataFrame:
    """Return a dated frame with the asset A, or with *columns*."""
    columns = columns or {"A": list(values)}
    n = len(next(iter(columns.values())))
    dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(n)]
    return pl.DataFrame({"date": dates, **{k: pl.Series(v, dtype=pl.Float64) for k, v in columns.items()}})


@pytest.mark.parametrize(
    ("prices", "max_gap", "expected"),
    [
        ([1.0, None, 3.0], 1, [1.0, 1.0, 3.0]),
        ([1.0, math.nan, 3.0], 1, [1.0, 1.0, 3.0]),
        ([1.0, None, math.nan, 4.0], 2, [1.0, 1.0, 1.0, 4.0]),
        ([1.0, None, None, 4.0], 1, [1.0, None, None, 4.0]),
        ([1.0, None, 3.0, None, None, 6.0], 1, [1.0, 1.0, 3.0, None, None, 6.0]),
        ([None, 2.0, None], 5, [None, 2.0, None]),
        ([None, None], 5, [None, None]),
        ([1.0, 2.0], 5, [1.0, 2.0]),
        ([], 5, []),
    ],
)
def test_fill_short_gaps(prices: list[float | None], max_gap: int, expected: list[float | None]) -> None:
    """Only gaps of at most max_gap rows between two prices are filled."""
    frame = pl.DataFrame({"A": pl.Series(prices, dtype=pl.Float64)})
    assert _fill_short_gaps(frame, ["A"], max_gap)["A"].to_list() == expected


def test_types_and_columns_are_kept() -> None:
    """Whole-number prices stay whole, and other columns are not touched."""
    frame = pl.DataFrame({"label": ["x", None, "z"], "A": [1, None, 3], "B": [None, 5, None]})
    filled = _fill_short_gaps(frame, ["A", "B"], 1)
    assert filled.schema == frame.schema
    assert filled.to_dict(as_series=False) == {"label": ["x", None, "z"], "A": [1, 1, 3], "B": [None, 5, None]}


class TestData:
    """max_gap in Data.from_prices."""

    def test_short_gap(self) -> None:
        """The return is zero in the gap, and the move is booked afterwards."""
        data = Data.from_prices(_frame(*GAP), benchmark=_frame(M=GAP), max_gap=1)
        assert data.returns["A"].to_list() == pytest.approx([0.0, 0.1])
        assert data.benchmark["M"].to_list() == pytest.approx([0.0, 0.1])

    def test_long_gap_follows_the_null_strategy(self) -> None:
        """A gap that is too long is treated as without max_gap."""
        prices = _frame(100.0, None, None, 110.0, 121.0)
        assert Data.from_prices(prices, max_gap=1).returns["A"].to_list()[:3] == [None] * 3
        assert Data.from_prices(prices, max_gap=1, null_strategy="drop").stats.comp()["A"] == pytest.approx(0.21)
        with pytest.raises(NullsInReturnsError):
            Data.from_prices(prices, max_gap=1, null_strategy="raise")

    def test_filled_gap_is_not_missing(self) -> None:
        """The strategy sees the filled prices."""
        assert Data.from_prices(_frame(*GAP), max_gap=1, null_strategy="raise").returns.height == 2


class TestPortfolio:
    """max_gap in the constructors of Portfolio."""

    def test_units(self) -> None:
        """Ten units earn the whole move."""
        portfolio = Portfolio.from_position(_frame(*GAP), _frame(10.0, 10.0, 10.0), aum=1e4, max_gap=1)
        assert portfolio.profit["profit"].to_list() == pytest.approx([0.0, 0.0, 100.0])

    def test_expression_sees_the_filled_prices(self) -> None:
        """A cash position that is computed from the prices has no gap."""
        portfolio = Portfolio.from_cash_position(_frame(*GAP), pl.col("A") * 10, aum=1e4, max_gap=1)
        assert portfolio.profit["profit"].sum() == pytest.approx(100.0)

    @pytest.mark.parametrize("weights", [[1.0, None, None], [1.0, 1.0, None]])
    def test_weights(self, weights: list[float | None]) -> None:
        """The simulation may also trade at the filled price."""
        portfolio = Portfolio.from_weights(_frame(*GAP), _frame(*weights), aum=1e3, max_gap=1)
        assert portfolio.nav_accumulated["NAV_accumulated"].to_list() == pytest.approx([1000.0, 1000.0, 1100.0])

    def test_weights_need_a_price(self) -> None:
        """Without max_gap the profit across the gap is undefined."""
        portfolio = Portfolio.from_weights(_frame(*GAP), _frame(1.0, 1.0, None), aum=1e3)
        with pytest.raises(UnpricedAssetError):
            _ = portfolio.profit

    def test_risk_position(self) -> None:
        """The volatility is computed from the filled prices."""
        prices = [100.0, 101.0, None, 103.0, 102.0, 104.0]
        filled = [100.0, 101.0, 101.0, 103.0, 102.0, 104.0]
        risk = _frame(*[1.0] * 6)
        actual = Portfolio.from_risk_position(_frame(*prices), risk, aum=1e4, vola=2, max_gap=1)
        expected = Portfolio.from_risk_position(_frame(*filled), risk, aum=1e4, vola=2)
        assert actual.cashposition.equals(expected.cashposition)

    def test_long_gap_raises(self) -> None:
        """A gap that is too long is not filled in part."""
        portfolio = Portfolio.from_position(
            _frame(100.0, None, None, 110.0), _frame(10.0, None, None, 10.0), aum=1e4, max_gap=1
        )
        with pytest.raises(UnpricedAssetError, match=r"at 2024-01-02.*max_gap"):
            _ = portfolio.profit


@pytest.mark.parametrize("build", [*CONSTRUCTORS, Data.from_prices])
@pytest.mark.parametrize(("max_gap", "error"), [(-1, ValueError), (1.5, TypeError), (True, TypeError)])
def test_invalid_max_gap(build: Callable[..., object], max_gap: object, error: type[Exception]) -> None:
    """The limit is a whole number that is not negative."""
    args = {} if build == Data.from_prices else {"aum": 1e4}
    frames = [_frame(1.0, 2.0)] * (2 if args else 1)
    with pytest.raises(error, match="max_gap must"):
        build(*frames, max_gap=max_gap, **args)


class TestPositionWithoutPrice:
    """A position on a day without a price is empty."""

    @pytest.mark.parametrize("build", CONSTRUCTORS[:3])
    @pytest.mark.parametrize("row", [0, 3, 5])
    @pytest.mark.parametrize("missing", [None, math.nan])
    def test_is_removed(self, build: Callable[..., Portfolio], row: int, missing: float | None) -> None:
        """This holds before the first price, in a gap and after the last price."""
        prices: list[float | None] = [100.0, 105.0, 110.0, 108.0, 112.0, 115.0]
        prices[row] = missing
        submitted = [-5.0] * 6
        left_empty = [None if i == row else -5.0 for i in range(6)]
        portfolio = build(_frame(*prices), _frame(*submitted), aum=1e4)
        assert portfolio.cashposition["A"][row] is None
        assert portfolio.units["A"][row] is None
        assert portfolio.cashposition.equals(build(_frame(*prices), _frame(*left_empty), aum=1e4).cashposition)

    @pytest.mark.parametrize("position", [1, 1.0])
    def test_direct_construction(self, position: float) -> None:
        """The other days keep their positions, of any numeric type."""
        prices, positions = _frame(*GAP).drop("date"), pl.DataFrame({"A": [position] * 3})
        assert Portfolio(prices=prices, cashposition=positions, aum=1e4).cashposition["A"].to_list() == [1, None, 1]

    def test_a_late_start_earns_its_profit(self) -> None:
        """Positions before the first price do not matter."""
        portfolio = Portfolio.from_position(_frame(None, 100.0, 110.0), _frame(5.0, 5.0, 5.0), aum=1e4)
        assert portfolio.profit["profit"].to_list() == pytest.approx([0.0, 0.0, 50.0])

    def test_holding_over_a_gap_raises(self) -> None:
        """The profit across the gap is undefined, unless max_gap fills it."""
        with pytest.raises(UnpricedAssetError):
            _ = Portfolio.from_position(_frame(*GAP), _frame(5.0, 5.0, 5.0), aum=1e4).profit
        filled = Portfolio.from_position(_frame(*GAP), _frame(5.0, 5.0, 5.0), aum=1e4, max_gap=1)
        assert filled.profit["profit"].sum() == pytest.approx(50.0)

    @pytest.mark.parametrize("build", CONSTRUCTORS)
    def test_different_length_comes_first(self, build: Callable[..., Portfolio]) -> None:
        """Frames of different length are reported as such."""
        with pytest.raises(RowCountMismatchError):
            build(_frame(*GAP), _frame(1.0, 1.0).drop("date"), aum=1e4)

    def test_different_dates_come_first(self) -> None:
        """Positions of other days are reported as such."""
        later = _frame(1.0, 1.0, 1.0).with_columns(pl.col("date").dt.offset_by("1d"))
        with pytest.raises(DateMismatchError):
            Portfolio.from_position(_frame(*GAP), later, aum=1e4)


class TestDerivedPortfolios:
    """Transforms do not hold an asset on days without a price."""

    portfolio = Portfolio.from_cash_position(
        _frame(A=[None, 100.0, 110.0, 121.0, None], B=[100.0, 101.0, 102.0, 103.0, 104.0]),
        _frame(A=[None, 1e3, 2e3, 3e3, None], B=[1e3] * 5),
        aum=1e4,
    )

    @pytest.mark.parametrize(
        ("derive", "expected"),
        [
            (lambda p: p.lag(1), [None, None, 1.1e3, 2.2e3, None]),
            (lambda p: p.lag(-1), [None, 2e3 / 1.1, 3e3 / 1.1, 3e3, None]),
            (lambda p: p.smoothed_holding(1), [None, 1e3, 1.55e3, 2.6e3, None]),
            (lambda p: p.tilt, [None, 2e3, 2e3, 2e3, None]),
            (lambda p: p.timing, [None, -1e3, 0.0, 1e3, None]),
            (lambda p: p.truncate(start=1), [1e3, 2e3, 3e3, None]),
        ],
    )
    def test_positions(self, derive: Callable[[Portfolio], Portfolio], expected: list[float | None]) -> None:
        """Positions remain only where there is a price."""
        assert derive(self.portfolio).cashposition["A"].to_list() == pytest.approx(expected)

    def test_tilt_and_timing_add_up(self) -> None:
        """The decomposition still explains the whole profit."""
        total = self.portfolio.tilt.profit["profit"] + self.portfolio.timing.profit["profit"]
        assert total.to_list() == pytest.approx(self.portfolio.profit["profit"].to_list())
