"""NAV & returns chain mixin for Portfolio."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from ._cache import cached_in_slot
from ._portfolio_base import _PortfolioMembers
from ._portfolio_dates import _asset_columns
from .exceptions import InfinitePositionError, MissingDateColumnError, NoAssetColumnsError, UnpricedAssetError


def _check_profit_inputs(prices: pl.DataFrame, positions: pl.DataFrame, asset: str) -> None:
    """Require everything that is needed to compute the profit of *asset*.

    An asset that is never held needs no prices. One that is held needs a price
    in every row between its first and its last one. Prices may be missing
    before and after that, for an asset that starts or stops trading. Missing
    positions count as zero.

    Args:
        prices: Price frame.
        positions: Cash-position frame.
        asset: Name of the asset.

    Raises:
        InfinitePositionError: If a position is infinite.
        UnpricedAssetError: If a price is missing in between, zero or infinite.
    """

    def when(row: int) -> object:
        """Return the date of *row*, or the row number without dates."""
        return prices["date"][row] if "date" in prices.columns else f"row {row}"

    position = positions[asset].cast(pl.Float64).fill_nan(None)
    if not (position != 0.0).any():
        return

    price = prices[asset].cast(pl.Float64).fill_nan(None)
    traded = price.is_not_null().cum_sum() > 0
    trades_later = price.is_not_null().reverse().cum_sum().reverse() > 0
    usable = (price.is_finite() & (price != 0.0)).fill_null(False)
    unusable = (traded & trades_later & ~usable).arg_true()
    if not unusable.is_empty():
        raise UnpricedAssetError(asset, price[unusable[0]], when(unusable[0]))

    # Checked last: an infinite price also makes the position of from_position infinite.
    infinite = position.is_infinite().arg_true()
    if not infinite.is_empty():
        raise InfinitePositionError(asset, when(infinite[0]))


class PortfolioNavMixin(_PortfolioMembers):
    """Mixin providing NAV & returns chain properties for Portfolio."""

    if TYPE_CHECKING:
        _profits_cache: pl.DataFrame | None
        _returns_cache: pl.DataFrame | None

        @staticmethod
        def _assert_clean_series(series: pl.Series, name: str = "") -> None:
            """Raise ValueError if *series* contains nulls or non-finite values."""
            ...

    @property
    @cached_in_slot("_profits_cache")
    def profits(self) -> pl.DataFrame:
        """Compute per-asset daily cash profits, preserving non-numeric columns.

        Returns:
            pl.DataFrame: Per-asset daily profit series along with any
            non-numeric columns (e.g., ``'date'``).  When the portfolio
            carries ``realized_costs`` they are deducted per asset, so the
            series is net of the trading costs actually paid.

        The result is cached after first access so repeated calls are O(1).

        Note:
            Caching is not thread-safe.  Concurrent access from multiple
            threads may trigger redundant computation, but will never produce
            incorrect results because each thread stores the same deterministic
            value.

        Raises:
            UnpricedAssetError: If an asset that is held at any time has a zero
                or infinite price, or a missing one between two known prices.
            InfinitePositionError: If a position is infinite.

        Examples:
            >>> from jquantstats.portfolio import Portfolio
            >>> import polars as pl
            >>> prices = pl.DataFrame({"A": [100.0, 110.0, 105.0]})
            >>> pos = pl.DataFrame({"A": [1000.0, 1000.0, 1000.0]})
            >>> pf = Portfolio(prices=prices, cashposition=pos, aum=1e6)
            >>> pf.profits.columns
            ['A']
        """
        assets = _asset_columns(self.prices)
        for asset in assets:
            _check_profit_inputs(self.prices, self.cashposition, asset)

        result = self.prices.with_columns(
            (self.prices[asset].pct_change().fill_null(0.0) * self.cashposition[asset].shift(n=1).fill_null(0.0)).alias(
                asset
            )
            for asset in assets
        )

        if assets:
            result = result.with_columns(
                pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(0.0).fill_null(0.0).alias(c) for c in assets
            )

        if self.realized_costs is not None:
            costs = self.realized_costs
            result = result.with_columns(
                (pl.col(asset) - costs[asset].fill_null(0.0)).alias(asset) for asset in assets if asset in costs.columns
            )

        return result

    @property
    def profit(self) -> pl.DataFrame:
        """Return total daily portfolio profit including the ``'date'`` column.

        Aggregates per-asset profits into a single ``'profit'`` column and
        validates that no day's total profit is NaN/null.

        Raises:
            NoAssetColumnsError: If the profits frame has no numeric asset columns.
        """
        df_profits = self.profits
        assets = _asset_columns(df_profits)

        if not assets:
            raise NoAssetColumnsError("profits")

        non_assets = [c for c in df_profits.columns if c not in set(assets)]

        portfolio_daily_profit = pl.sum_horizontal([pl.col(c).fill_null(0.0) for c in assets]).alias("profit")
        result = df_profits.select([*non_assets, portfolio_daily_profit])

        self._assert_clean_series(series=result["profit"])
        return result

    @property
    def nav_accumulated(self) -> pl.DataFrame:
        """Compute cumulative additive NAV of the portfolio, preserving ``'date'``."""
        return self.profit.with_columns((pl.col("profit").cum_sum() + self.aum).alias("NAV_accumulated"))

    @property
    def _return_base(self) -> pl.Series:
        """Capital each period's profit is measured against.

        The constant ``aum`` for a fixed-notional book; the previous period's
        accumulated NAV (``aum`` on the first row) when ``compounding`` is set.

        Returns:
            pl.Series: One denominator per row, aligned with `profit`.
        """
        if not self.compounding:
            return pl.repeat(self.aum, self.prices.height, eager=True, dtype=pl.Float64)
        return self.nav_accumulated["NAV_accumulated"].shift(1).fill_null(self.aum)

    @property
    @cached_in_slot("_returns_cache")
    def returns(self) -> pl.DataFrame:
        """Return daily returns as profit scaled by capital, preserving ``'date'``.

        The returned DataFrame contains the original ``'date'`` column, the
        ``'profit'`` and ``'NAV_accumulated'`` columns, and a ``'returns'``
        column holding profit divided by capital.  Capital is the constant AUM
        by default, and the previous period's NAV when the portfolio is
        ``compounding`` — in which case compounding `returns` reproduces
        ``NAV_accumulated`` exactly.

        The result is cached after first access so repeated calls are O(1).

        Note:
            Caching is not thread-safe.  Concurrent access from multiple
            threads may trigger redundant computation, but will never produce
            incorrect results because each thread stores the same deterministic
            value.
        """
        return self.nav_accumulated.with_columns(
            (pl.col("profit") / self._return_base).alias("returns"),
        )

    @property
    def monthly(self) -> pl.DataFrame:
        """Return monthly compounded returns and calendar columns.

        Aggregates daily returns (profit/AUM) by calendar month and computes
        the compounded monthly return: prod(1 + r_d) - 1. The resulting frame
        includes:

        - ``date``: month-end label as a Polars Date (end of the grouping window)
        - ``returns``: compounded monthly return
        - ``NAV_accumulated``: last NAV within the month
        - ``profit``: summed profit within the month
        - ``year``: integer year (e.g., 2020)
        - ``month``: integer month number (1-12)
        - ``month_name``: abbreviated month name (e.g., ``"Jan"``, ``"Feb"``)

        Raises:
            MissingDateColumnError: If the portfolio data has no ``'date'``
                column.
        """
        if "date" not in self.prices.columns or not self.prices["date"].dtype.is_temporal():
            raise MissingDateColumnError("monthly")
        daily = self.returns.select(["date", "returns", "profit", "NAV_accumulated"])
        monthly = (
            daily.group_by_dynamic(
                "date",
                every="1mo",
                period="1mo",
                label="left",
                closed="right",
            )
            .agg(
                [
                    pl.col("profit").sum().alias("profit"),
                    pl.col("NAV_accumulated").last().alias("NAV_accumulated"),
                    (pl.col("returns") + 1.0).product().alias("gross"),
                ]
            )
            .with_columns((pl.col("gross") - 1.0).alias("returns"))
            .select(["date", "returns", "NAV_accumulated", "profit"])
            .with_columns(
                [
                    pl.col("date").dt.year().alias("year"),
                    pl.col("date").dt.month().alias("month"),
                    pl.col("date").dt.strftime("%b").alias("month_name"),
                ]
            )
            .sort("date")
        )
        return monthly

    @property
    def nav_compounded(self) -> pl.DataFrame:
        """Compute compounded NAV from returns (profit/AUM), preserving ``'date'``."""
        return self.returns.with_columns(((pl.col("returns") + 1.0).cum_prod() * self.aum).alias("NAV_compounded"))

    @property
    def highwater(self) -> pl.DataFrame:
        """Return the cumulative maximum of NAV as the high-water mark series.

        The resulting DataFrame preserves the ``'date'`` column and adds a
        ``'highwater'`` column computed as the cumulative maximum of
        ``'NAV_accumulated'``, starting from the initial capital ``aum``.
        """
        return self.returns.with_columns(
            pl.col("NAV_accumulated").cum_max().clip(lower_bound=self.aum).alias("highwater")
        )

    @property
    def drawdown(self) -> pl.DataFrame:
        """Return drawdown as the distance from high-water mark to current NAV.

        Computes ``'drawdown'`` = ``'highwater'`` - ``'NAV_accumulated'`` and
        preserves the ``'date'`` column alongside the intermediate columns.
        """
        return self.highwater.with_columns(
            (pl.col("highwater") - pl.col("NAV_accumulated")).alias("drawdown"),
            ((pl.col("highwater") - pl.col("NAV_accumulated")) / pl.col("highwater")).alias("drawdown_pct"),
        )

    @property
    def all(self) -> pl.DataFrame:
        """Return a merged view of drawdown and compounded NAV.

        When a ``'date'`` column is present the two frames are joined on that
        column to ensure temporal alignment.  When the data is integer-indexed
        (no ``'date'`` column) the frames are stacked horizontally — they are
        guaranteed to have identical row counts because both are derived from
        the same source portfolio.
        """
        left = self.drawdown
        if "date" in left.columns:
            right = self.nav_compounded.select(["date", "NAV_compounded"])
            return left.join(right, on="date", how="inner")
        else:
            right = self.nav_compounded.select(["NAV_compounded"])
            return left.hstack(right)
