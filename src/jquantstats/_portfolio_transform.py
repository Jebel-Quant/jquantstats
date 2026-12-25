"""Range/lag/smoothing transforms and correlation mixin for Portfolio.

`PortfolioTransformMixin` groups the methods that derive a *new* Portfolio
from an existing one (`truncate`, `lag`, `smoothed_holding`) plus the
`correlation` utility. New portfolios are built through
``type(self).from_cash_position`` so the transforms inherit the standard
construction path and return the concrete ``Self`` type.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import TYPE_CHECKING, Self, cast

import polars as pl

from ._portfolio_base import _PortfolioMembers
from ._portfolio_dates import _asset_columns

if TYPE_CHECKING:
    from ._cost_model import CostModel
from ._truncate import resolve_bounds


def _priced_units(prices: pl.Series, cash: pl.Series) -> tuple[pl.Series, pl.Series]:
    """Return the units of an asset, and on which rows its price can value them.

    Args:
        prices: Prices of the asset.
        cash: Its cash positions, with the same number of rows. A missing value
            on a day with a price means zero.

    Returns:
        The units, null where the price is missing, zero or infinite, and a mask
        that is True on the other rows.
    """
    price, position = (series.cast(pl.Float64).fill_nan(None) for series in (prices, cash))
    usable = (price.is_finite() & (price != 0.0)).fill_null(False)
    return pl.select(pl.when(usable).then(position.fill_null(0.0) / price)).to_series(), usable


def _smooth_units(prices: pl.Series, cash: pl.Series, window: int) -> pl.Series:
    """Average the units of an asset over *window* rows and value them at the prices of the last one.

    Args:
        prices: Prices of the asset.
        cash: Its cash positions, with the same number of rows.
        window: Number of rows, of which those without a price are left out.

    Returns:
        The new cash positions, under the name of *cash*. On a zero or infinite
        price they are averaged instead, so that the profit still reports the
        price of an asset that is held.
    """
    units, usable = _priced_units(prices, cash)
    position = cash.cast(pl.Float64).fill_nan(None).fill_null(0.0)
    mean_units, mean_position = (series.rolling_mean(window, min_samples=1) for series in (units, position))
    smoothed = pl.when(usable).then(mean_units * prices.cast(pl.Float64)).otherwise(mean_position)
    return pl.select(smoothed.alias(cash.name)).to_series()


def _shift_units(prices: pl.Series, cash: pl.Series, n: int) -> pl.Series:
    """Shift the units of an asset by *n* rows and value them at the prices of the new rows.

    Args:
        prices: Prices of the asset.
        cash: Its cash positions, with the same number of rows.
        n: Number of rows to shift; negative values lead.

    Returns:
        The new cash positions, under the name of *cash*. A zero or infinite
        price has no units. There the cash position is shifted instead, so that
        the profit still reports the price of an asset that is held.
    """
    price, position = (series.cast(pl.Float64).fill_nan(None) for series in (prices, cash))
    units, usable = _priced_units(prices, cash)
    shifted = pl.when(usable).then(units.forward_fill().shift(n) * price).otherwise(position.shift(n))
    return pl.select(shifted.alias(cash.name)).to_series()


def _returns(prices: pl.Series) -> pl.Series:
    """Return the changes between consecutive prices, null where either price is unusable.

    Args:
        prices: Prices of an asset.

    Returns:
        The returns, null on the first row and around missing, zero or infinite prices.
    """
    price = prices.cast(pl.Float64)
    price = price.set(~(price.is_finite() & (price != 0.0)).fill_null(False), None)
    return price / price.shift(1) - 1.0


def _pairwise_correlation(frame: pl.DataFrame) -> pl.DataFrame:
    """Correlate all columns, each pair on the rows on which both have a value.

    Args:
        frame: Numeric columns, null where there is no value.

    Returns:
        The symmetric matrix, with the columns of *frame*.
    """
    names = frame.columns
    pairs = [(i, j) for i in range(len(names)) for j in range(i, len(names))]
    # Rounding can put a perfect correlation just outside of the range.
    row = frame.select(
        pl.corr(names[i], names[j]).clip(-1.0, 1.0).fill_null(float("nan")).alias(f"{i},{j}") for i, j in pairs
    ).row(0)
    value = dict(zip(pairs, row, strict=True))
    return pl.DataFrame(
        {name: [value[min(i, j), max(i, j)] for i in range(len(names))] for j, name in enumerate(names)}
    )


class PortfolioTransformMixin(_PortfolioMembers):
    """Mixin providing range/lag/smoothing transforms and correlation for Portfolio."""

    if TYPE_CHECKING:

        @classmethod
        def from_cash_position(
            cls,
            prices: pl.DataFrame,
            cash_position: pl.DataFrame,
            aum: float,
            cost_per_unit: float = 0.0,
            cost_bps: float = 0.0,
            cost_model: CostModel | None = None,
            annual_fee: float = 0.0,
            compounding: bool = False,
            realized_costs: pl.DataFrame | None = None,
        ) -> Self:
            """Create a Portfolio directly from cash positions aligned with prices."""
            ...

    # ── Shared construction helpers ────────────────────────────────────────────

    def _rebuild(
        self,
        cash_position: pl.DataFrame,
        prices: pl.DataFrame | None = None,
        aum: float | None = None,
        realized_costs: pl.DataFrame | None = None,
    ) -> Self:
        """Build a new Portfolio of the same concrete type from derived frames.

        Every transform in this mixin ends the same way: hand the derived
        frames back to ``from_cash_position`` while carrying ``aum``, both
        cost parameters, the management fee and the ``compounding`` flag
        across unchanged.  Centralising that here keeps a new construction
        parameter from having to be threaded through each transform
        individually.

        Realised costs are *not* carried by default: they were paid on the
        original trades, and a transform that changes the positions trades
        differently.  Only `truncate`, which keeps the trades, passes them on.

        Positions that end up on a day without a price are removed.

        Args:
            cash_position: The derived cash-position frame.
            prices: The derived price frame; defaults to the current prices,
                which the lag and smoothing transforms leave untouched.
            aum: Starting capital of the new portfolio; defaults to the
                current ``aum``.
            realized_costs: Realised costs of the new portfolio; defaults to
                None.

        Returns:
            A new Portfolio of the same concrete type.
        """
        prices = self.prices if prices is None else prices
        return type(self).from_cash_position(
            prices=prices,
            cash_position=cash_position,
            aum=self.aum if aum is None else aum,
            cost_per_unit=self.cost_per_unit,
            cost_bps=self.cost_bps,
            annual_fee=self.annual_fee,
            compounding=self.compounding,
            realized_costs=realized_costs,
        )

    @property
    def _numeric_assets(self) -> list[str]:
        """Names of the numeric asset columns in the cash-position frame.

        Excludes ``'date'`` and any non-numeric column, so column-wise
        transforms touch only the asset series.

        Returns:
            The numeric asset column names, in frame order.
        """
        return [c for c in self.cashposition.columns if c != "date" and self.cashposition[c].dtype.is_numeric()]

    @staticmethod
    def _date_range_mask(
        start: date | datetime | str | int | None,
        end: date | datetime | str | int | None,
    ) -> pl.Expr:
        """Build the inclusive ``[start, end]`` filter over the ``'date'`` column.

        Args:
            start: Optional inclusive lower bound; no lower bound when None.
            end: Optional inclusive upper bound; no upper bound when None.

        Returns:
            A boolean Polars expression, ``lit(True)`` when both bounds are None.
        """
        cond = pl.lit(True)
        if start is not None:
            cond = cond & (pl.col("date") >= pl.lit(start))
        if end is not None:
            cond = cond & (pl.col("date") <= pl.lit(end))
        return cond

    @staticmethod
    def _row_slice_bounds(start: int | None, end: int | None, height: int) -> tuple[int, int]:
        """Resolve integer row bounds into an ``(offset, length)`` slice.

        Bounds arrive already validated by `resolve_bounds`, so this only
        substitutes the open-ended defaults.

        Args:
            start: Optional inclusive lower row index; 0 when None.
            end: Optional inclusive upper row index; the last row when None.
            height: Row count of the frame being sliced.

        Returns:
            The ``(offset, length)`` pair to pass to ``DataFrame.slice``.
            ``length`` is clamped at 0 so an inverted range yields an empty
            frame rather than a negative slice.
        """
        row_start = start if start is not None else 0
        row_end = end + 1 if end is not None else height
        return row_start, max(0, row_end - row_start)

    # ── Transforms ─────────────────────────────────────────────────────────────

    def truncate(
        self,
        start: date | datetime | str | int | None = None,
        end: date | datetime | str | int | None = None,
    ) -> Self:
        """Return a new Portfolio truncated to the inclusive [start, end] range.

        **The bound type picks the axis.**  A ``date``, ``datetime`` or ISO-8601
        string is compared against the ``'date'`` column; an ``int`` is a 0-based
        row index and slices positionally.  Row indices work on a dated portfolio
        too — ``truncate(start=10)`` drops the first ten rows — but the two kinds
        cannot be combined in one call.

        A portfolio with no ``'date'`` column accepts row indices only.

        In all cases the ``aum`` value is preserved.

        Args:
            start: Optional inclusive lower bound.  A ``date``/``datetime``, an
                ISO-8601 string, or an ``int`` row index; ``int`` only when there
                is no ``'date'`` column.
            end: Optional inclusive upper bound.  Same type rules as ``start``,
                and must address the same axis.

        Returns:
            A new Portfolio instance with prices and cash positions filtered
            to the specified range.

        Raises:
            IntegerIndexBoundError: When the portfolio has no ``'date'`` column
                and a bound is not an ``int``.
            InvalidTruncateBoundError: When a bound is of an unsupported type,
                or is a string that is not ISO-8601.
            MixedTruncateBoundsError: When one bound is a row index and the
                other a date.
        """
        mode, lower, upper = resolve_bounds(start, end, temporal="date" in self.prices.columns)

        rows = self.prices.with_row_index("_row")
        if mode == "dates":
            rows = rows.filter(self._date_range_mask(lower, upper))
        else:
            # "none" resolves to a full-width slice, so it needs no separate branch.
            # The casts record what resolve_bounds guarantees for these modes but
            # cannot express in its return type.
            offset, length = self._row_slice_bounds(
                cast("int | None", lower), cast("int | None", upper), self.prices.height
            )
            rows = rows.slice(offset, length)
        kept = rows["_row"]
        pr = self.prices[kept]
        cp = self.cashposition[kept]
        if kept.is_empty():
            return self._rebuild(prices=pr, cash_position=cp)

        # A compounding book sized its positions off the NAV it had reached, so
        # the window starts from that NAV rather than from the original aum.
        aum = float(self.nav_accumulated["NAV_accumulated"][kept[0]]) if self.compounding else self.aum
        costs = None
        if self.realized_costs is not None:
            # The first kept row's trades happened before the window opens: they
            # are already inside its starting capital.
            is_first = pl.int_range(pl.len()) == 0
            costs = self.realized_costs[kept]
            costs = costs.with_columns(
                pl.when(is_first).then(0.0).otherwise(pl.col(c)).alias(c) for c in self.assets if c in costs.columns
            )
        return self._rebuild(prices=pr, cash_position=cp, aum=aum, realized_costs=costs)

    def lag(self, n: int) -> Self:
        """Return a new Portfolio that holds the same units ``n`` steps later.

        The units are shifted, not the cash positions: an order that is filled
        a day late buys the same number of units, at the price of that day.
        A portfolio that does not trade therefore does not trade after a lag
        either.  Positive ``n`` delays the positions, negative ``n`` leads them
        and ``n == 0`` returns the current portfolio unchanged.

        Notes:
            The rows at the start (or at the end, for a negative ``n``) that
            have no units to take over are null, which counts as zero.  Units
            are carried forward over days without a price before the shift, so
            such a day does not close a position.

        Args:
            n: Number of rows to shift (can be negative, zero, or positive).

        Returns:
            A new Portfolio instance with lagged units and the same prices/AUM
            as the original.

        Examples:
            >>> import polars as pl
            >>> from jquantstats.portfolio import Portfolio
            >>> prices = pl.DataFrame({"A": [100.0, 110.0, 120.0]})
            >>> units = pl.DataFrame({"A": [5.0, 5.0, 5.0]})
            >>> pf = Portfolio.from_position(prices=prices, position=units, aum=1000.0)
            >>> pf.lag(1).units["A"].to_list()
            [None, 5.0, 5.0]
        """
        if not isinstance(n, int):
            raise TypeError(f"n must be an integer, got {type(n).__name__}")  # noqa: TRY003
        if n == 0:
            return self

        cp_lagged = self.cashposition.with_columns(
            _shift_units(self.prices[c], self.cashposition[c], n) for c in self._numeric_assets
        )
        return self._rebuild(cash_position=cp_lagged)

    def smoothed_holding(self, n: int) -> Self:
        """Return a new Portfolio with units smoothed by a rolling mean.

        Averages the units of each asset over a trailing window, and values them
        at the prices of the day. A portfolio that does not trade is therefore
        not changed. The window length is ``n + 1`` so that:

        - n=0 returns the original portfolio (no smoothing),
        - n=1 averages the current and previous units,
        - n=k averages the current and last k units.

        An empty position counts as zero, so an exit is spread over ``n + 1``
        steps. Days without a price are left out of the average.

        Args:
            n: Non-negative integer specifying how many previous steps to
                include.

        Returns:
            A new Portfolio with smoothed units and the same
            prices/AUM.
        """
        if not isinstance(n, int):
            raise TypeError(f"n must be an integer, got {type(n).__name__}")  # noqa: TRY003
        if n < 0:
            raise ValueError(f"n must be a non-negative integer, got {n}")  # noqa: TRY003
        if n == 0:
            return self

        window = n + 1
        cp_smoothed = self.cashposition.with_columns(
            _smooth_units(self.prices[c], self.cashposition[c], window) for c in self._numeric_assets
        )
        return self._rebuild(cash_position=cp_smoothed)

    # ── Utility ────────────────────────────────────────────────────────────────

    def correlation(self, frame: pl.DataFrame, name: str = "portfolio") -> pl.DataFrame:
        """Compute a correlation matrix of asset returns plus the portfolio.

        Computes percentage changes for all numeric columns in ``frame``,
        appends the portfolio profit series under the provided ``name``, and
        returns the Pearson correlation matrix across all numeric columns.

        Each pair is compared on the days on which both series have a value.
        An asset has no return on a day without a price, on the day after it,
        and on the first row.

        Args:
            frame: A Polars DataFrame containing at least the asset price
                columns (and a date column which will be ignored if
                non-numeric).
            name: The column name to use when adding the portfolio profit
                series to the input frame.

        Returns:
            A square Polars DataFrame where each cell is the correlation
            between a pair of series (values in [-1, 1]), or NaN if the two
            share fewer than two days or one of them is constant.
        """
        returns = frame.select(_returns(frame[asset]) for asset in _asset_columns(frame))
        return _pairwise_correlation(returns.with_columns(pl.Series(name, self.profit["profit"])))
