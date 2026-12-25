"""Cost analysis mixin for Portfolio."""

from __future__ import annotations

import math

import numpy as np
import polars as pl

from ._cost_model import _validate_cost
from ._portfolio_base import _PortfolioMembers
from ._portfolio_dates import _asset_columns
from ._portfolio_turnover import _traded_units
from ._stats._core import _std_is_negligible
from .exceptions import AssetMismatchError, InvalidMaxBpsError, NegativeAnnualFeeError, NegativeCostBpsError


def _check_realized_costs(prices: pl.DataFrame, costs: pl.DataFrame) -> None:
    """Require realized costs of known assets that are finite and not negative.

    Args:
        prices: Price frame.
        costs: Costs paid per asset and row. An asset without a column, and an
            empty value, count as no cost.

    Raises:
        AssetMismatchError: If there are costs for an asset without prices.
        ValueError: If a cost is NaN, infinite or negative.
    """
    assets = _asset_columns(costs)
    unknown = [asset for asset in assets if asset not in _asset_columns(prices)]
    if unknown:
        raise AssetMismatchError("realized_costs", [], unknown)
    for asset in assets:
        paid = costs[asset].cast(pl.Float64).drop_nulls()
        invalid = paid.filter(~paid.is_finite() | (paid < 0.0))
        if not invalid.is_empty():
            _validate_cost(f"realized_costs of '{asset}'", invalid[0])


class PortfolioCostMixin(_PortfolioMembers):
    """Mixin providing cost analysis methods for Portfolio."""

    @property
    def position_delta_costs(self) -> pl.DataFrame:
        """Daily trading cost using the position-delta model.

        Computes the per-period cost as::

            cost_t = sum_i( |u_{i,t} - u_{i,t-1}| ) * cost_per_unit

        where ``u_{i,t}`` are the units (shares) held of asset *i* at time
        *t*, i.e. its cash position divided by its price, and
        ``cost_per_unit`` is the one-way cost per unit traded.  These are the
        trades that `turnover` counts, so a price move alone costs nothing.  A missing position counts as
        zero, and an asset that stops trading while it is held is never sold,
        so its exit costs nothing.
        The first row is always zero because there is no prior position to
        form a difference against.

        Returns:
            pl.DataFrame: Frame with an optional ``'date'`` column and a
            ``'cost'`` column (absolute cash cost per period).

        Examples:
            >>> from jquantstats.portfolio import Portfolio
            >>> import polars as pl
            >>> from datetime import date
            >>> _d = [date(2020, 1, 1), date(2020, 1, 2), date(2020, 1, 3)]
            >>> prices = pl.DataFrame({"date": _d, "A": [100.0, 110.0, 125.0]})
            >>> units = pl.DataFrame({"date": _d, "A": [10.0, 20.0, 5.0]})
            >>> pf = Portfolio.from_position(prices, units, aum=1e5, cost_per_unit=0.01)
            >>> [round(cost, 6) for cost in pf.position_delta_costs["cost"].to_list()]
            [0.0, 0.1, 0.15]
        """
        units = self.units
        traded = pl.select(_traded_units(self.prices[a], units[a]).alias(a) for a in self.assets)
        cost = traded.select((pl.sum_horizontal(pl.all()) * self.cost_per_unit).alias("cost"))
        if "date" in self.cashposition.columns:
            return cost.insert_column(0, self.cashposition["date"])
        return cost

    @property
    def net_cost_nav(self) -> pl.DataFrame:
        """Net-of-cost cumulative additive NAV using the position-delta cost model.

        Deducts `position_delta_costs` from daily portfolio profit and
        computes the running cumulative sum offset by AUM.  The result
        represents the realised NAV path a strategy would achieve after paying
        ``cost_per_unit`` on every unit traded.

        When ``cost_per_unit`` is zero the result equals `nav_accumulated`.

        Returns:
            pl.DataFrame: Frame with an optional ``'date'`` column,
            ``'profit'``, ``'cost'``, and ``'NAV_accumulated_net'`` columns.

        Examples:
            >>> from jquantstats.portfolio import Portfolio
            >>> import polars as pl
            >>> from datetime import date
            >>> _d = [date(2020, 1, 1), date(2020, 1, 2), date(2020, 1, 3)]
            >>> prices = pl.DataFrame({"date": _d, "A": [100.0, 110.0, 121.0]})
            >>> pos = pl.DataFrame({"date": _d, "A": [1000.0, 1200.0, 900.0]})
            >>> pf = Portfolio(prices=prices, cashposition=pos, aum=1e5, cost_per_unit=0.0)
            >>> net = pf.net_cost_nav
            >>> list(net.columns)
            ['date', 'profit', 'cost', 'NAV_accumulated_net']
        """
        profit_df = self.profit
        cost_df = self.position_delta_costs
        if "date" in profit_df.columns:
            df = profit_df.join(cost_df, on="date", how="left")
        else:
            df = profit_df.hstack(cost_df.select(["cost"]))
        return df.with_columns(((pl.col("profit") - pl.col("cost")).cum_sum() + self.aum).alias("NAV_accumulated_net"))

    def cost_adjusted_returns(self, cost_bps: float | None = None) -> pl.DataFrame:
        """Return daily portfolio returns net of estimated one-way trading costs.

        Trading costs are modelled as a linear function of daily one-way
        turnover: for every unit of AUM traded, the strategy incurs
        ``cost_bps`` basis points (i.e. ``cost_bps / 10_000`` fractional
        cost). The daily cost deduction is therefore::

            daily_cost = turnover * (cost_bps / 10_000)

        where ``turnover`` is the fraction-of-AUM one-way turnover already
        computed by `turnover`.  The deduction is applied to the
        ``returns`` column of `returns`, leaving all other columns
        (including ``date``) untouched.

        Args:
            cost_bps: One-way trading cost in basis points per unit of AUM
                traded.  Must be non-negative.  Defaults to ``self.cost_bps``
                set at construction time.

        Returns:
            pl.DataFrame: Same schema as `returns` but with the
            ``returns`` column reduced by the per-period trading cost.

        Raises:
            TypeError: If ``cost_bps`` is not a number.
            ValueError: If ``cost_bps`` is not finite (NaN or infinity).
            NegativeCostBpsError: If ``cost_bps`` is negative.

        Examples:
            >>> from jquantstats.portfolio import Portfolio
            >>> import polars as pl
            >>> from datetime import date
            >>> _d = [date(2020, 1, 1), date(2020, 1, 2), date(2020, 1, 3)]
            >>> prices = pl.DataFrame({"date": _d, "A": [100.0, 110.0, 121.0]})
            >>> pos = pl.DataFrame({"date": _d, "A": [1000.0, 1200.0, 900.0]})
            >>> pf = Portfolio(prices=prices, cashposition=pos, aum=1e5)
            >>> adj = pf.cost_adjusted_returns(0.0)
            >>> float(adj["returns"][1]) == float(pf.returns["returns"][1])
            True
        """
        effective_bps = cost_bps if cost_bps is not None else self.cost_bps
        if isinstance(effective_bps, bool) or not isinstance(effective_bps, int | float):
            raise TypeError(f"cost_bps must be a number, got {type(effective_bps).__name__}")  # noqa: TRY003
        effective_bps = float(effective_bps)
        if not math.isfinite(effective_bps):
            raise ValueError(f"cost_bps must be finite, got {effective_bps}")  # noqa: TRY003
        if effective_bps < 0:
            raise NegativeCostBpsError(effective_bps)
        base = self.returns
        daily_cost = self.turnover["turnover"] * (effective_bps / 10_000.0)
        return base.with_columns((pl.col("returns") - daily_cost).alias("returns"))

    def deduct_management_fee(
        self,
        annual_fee: float | None = None,
        base: pl.DataFrame | None = None,
    ) -> pl.DataFrame:
        """Return daily portfolio returns net of a flat annual management fee.

        Management fees accrue per calendar day on total AUM regardless of
        trading activity.  The per-period deduction is::

            daily_deduction_t = annual_fee * days_elapsed_t / 365

        where ``days_elapsed_t`` is the number of calendar days between row
        *t* and the previous row.  Weekends and holidays are therefore charged
        to the next trading day.  The first row always accrues zero (no prior
        date), consistent with the turnover convention.

        The deduction is linear and composes naturally with
        `cost_adjusted_returns`::

            adj = pf.cost_adjusted_returns(cost_bps=5)
            net = pf.deduct_management_fee(annual_fee=0.0085, base=adj)

        When no ``date`` column is present every period is assumed to span
        exactly one calendar day.

        Args:
            annual_fee: Flat annual management fee as a fraction (e.g. 0.0085
                for 85 bps).  Must be non-negative.  Defaults to
                ``self.annual_fee`` set at construction time.
            base: Returns DataFrame to deduct the fee from.  Must have the
                same schema as `returns` (``'returns'`` column, optional
                ``'date'`` column).  Defaults to ``self.returns``.

        Returns:
            pl.DataFrame: Same schema as *base* (or `returns`) but with the
            ``returns`` column reduced by the pro-rata daily fee.

        Raises:
            TypeError: If ``annual_fee`` is not a number.
            ValueError: If ``annual_fee`` is not finite (NaN or infinity).
            NegativeAnnualFeeError: If ``annual_fee`` is negative.

        Examples:
            >>> from jquantstats.portfolio import Portfolio
            >>> import polars as pl
            >>> from datetime import date
            >>> _d = [date(2020, 1, 1), date(2020, 1, 2), date(2020, 1, 3)]
            >>> prices = pl.DataFrame({"date": _d, "A": [100.0, 110.0, 121.0]})
            >>> pos = pl.DataFrame({"date": _d, "A": [1000.0, 1000.0, 1000.0]})
            >>> pf = Portfolio(prices=prices, cashposition=pos, aum=1e5)
            >>> net = pf.deduct_management_fee(annual_fee=0.0)
            >>> float(net["returns"][1]) == float(pf.returns["returns"][1])
            True
        """
        effective_fee = annual_fee if annual_fee is not None else self.annual_fee
        if isinstance(effective_fee, bool) or not isinstance(effective_fee, int | float):
            raise TypeError(f"annual_fee must be a number, got {type(effective_fee).__name__}")  # noqa: TRY003
        effective_fee = float(effective_fee)
        if not math.isfinite(effective_fee):
            raise ValueError(f"annual_fee must be finite, got {effective_fee}")  # noqa: TRY003
        if effective_fee < 0:
            raise NegativeAnnualFeeError(effective_fee)
        if base is None:
            base = self.returns
        if "date" in base.columns and base["date"].dtype.is_temporal():
            days_elapsed = base["date"].diff().dt.total_days().fill_null(0).cast(pl.Float64)
        else:
            days_elapsed = pl.Series([0.0] + [1.0] * (base.height - 1))
        daily_deduction = days_elapsed * (effective_fee / 365.0)
        return base.with_columns((pl.col("returns") - daily_deduction).alias("returns"))

    def trading_cost_impact(self, max_bps: int = 20) -> pl.DataFrame:
        """Estimate the impact of trading costs on the Sharpe ratio.

        Computes the annualised Sharpe ratio of cost-adjusted returns for
        each integer cost level from 0 up to and including ``max_bps`` basis
        points (1 bp = 0.01 %).  The result lets you quickly assess at what
        cost level the strategy's edge is eroded.

        Args:
            max_bps: Maximum one-way trading cost to evaluate, in basis
                points.  Defaults to 20 (i.e., evaluates 0, 1, 2, …, 20
                bps).  Must be a positive integer.

        Returns:
            pl.DataFrame: Frame with columns ``'cost_bps'`` (Int64) and
            ``'sharpe'`` (Float64), one row per cost level from 0 to
            ``max_bps`` inclusive.

        Raises:
            InvalidMaxBpsError: If ``max_bps`` is not a positive integer.

        Examples:
            >>> from jquantstats.portfolio import Portfolio
            >>> import polars as pl
            >>> from datetime import date, timedelta
            >>> import numpy as np
            >>> start = date(2020, 1, 1)
            >>> dates = pl.date_range(
            ...     start=start, end=start + timedelta(days=99), interval="1d", eager=True
            ... )
            >>> rng = np.random.default_rng(0)
            >>> prices = pl.DataFrame({
            ...     "date": dates,
            ...     "A": pl.Series(np.cumprod(1 + rng.normal(0.001, 0.01, 100)) * 100),
            ... })
            >>> pos = pl.DataFrame({"date": dates, "A": pl.Series(np.ones(100) * 1000.0)})
            >>> pf = Portfolio(prices=prices, cashposition=pos, aum=1e5)
            >>> impact = pf.trading_cost_impact(max_bps=5)
            >>> list(impact["cost_bps"])
            [0, 1, 2, 3, 4, 5]
        """
        if not isinstance(max_bps, int) or max_bps < 1:
            raise InvalidMaxBpsError(max_bps)
        periods = self.data._periods_per_year  # one Data object, outside the loop
        sqrt_periods = float(np.sqrt(periods))
        cost_levels = list(range(max_bps + 1))

        # Extract base returns and turnover once — O(1) allocations regardless of max_bps
        base_rets = self.returns["returns"]
        turnover_s = self.turnover["turnover"]

        # Build all cost-adjusted return columns in one vectorised DataFrame construction,
        # then compute means and stds in a single aggregate pass (no per-iteration allocation).
        sweep = pl.DataFrame({str(bps): base_rets - turnover_s * (bps / 10_000.0) for bps in cost_levels})
        means_row = sweep.mean().row(0)
        stds_row = sweep.std(ddof=1).row(0)

        sharpe_values: list[float] = []
        for mean_raw, std_raw in zip(means_row, stds_row, strict=False):
            mean_val = 0.0 if mean_raw is None else float(mean_raw)
            if _std_is_negligible(std_raw, mean_val):
                sharpe_values.append(float("nan"))
            else:
                sharpe_values.append(mean_val / float(std_raw) * sqrt_periods)
        return pl.DataFrame({"cost_bps": pl.Series(cost_levels, dtype=pl.Int64), "sharpe": pl.Series(sharpe_values)})
