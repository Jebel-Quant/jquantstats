"""Attribution mixin for Portfolio: tilt/timing and group (Brinson-Fachler)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Self

import numpy as np
import polars as pl

from . import _group_attribution as _ga
from ._cache import cached_in_slot
from ._portfolio_base import _PortfolioMembers
from ._portfolio_dates import _check_dates, _normalise_date_column
from ._price_gaps import _clear_unpriced_positions, _fill_empty_positions
from .exceptions import RowCountMismatchError

if TYPE_CHECKING:
    from ._cost_model import CostModel


def _held(frame: pl.DataFrame, assets: list[str]) -> np.ndarray:
    """Return *frame*'s asset columns lagged one row: what was held over each period.

    Args:
        frame: Positions or weights, one column per asset.
        assets: Asset columns, in the order wanted.

    Returns:
        One row per period and one column per asset, zero on the first row.
    """
    return frame.select(pl.col(a).cast(pl.Float64).shift(1).fill_null(0.0) for a in assets).to_numpy()


def _benchmark_holdings(weights: pl.DataFrame, assets: list[str], prices: pl.DataFrame) -> np.ndarray:
    """Validate benchmark weights and return what the benchmark held over each period.

    Args:
        weights: Benchmark weights per asset; assets without a column get zero
            weight. A date column must match the dates of *prices*.
        assets: The portfolio's assets.
        prices: The portfolio's prices, which the weights are paired with by row.

    Returns:
        The lagged weights, as from `_held`.

    Raises:
        RowCountMismatchError: If *weights* and *prices* differ in length.
        DateMismatchError: If both have dates and these differ.
        ValueError: If *weights* has columns that are not assets.
    """
    if weights.height != prices.height:
        raise RowCountMismatchError(prices.height, weights.height, "benchmark_weights")
    weights = _normalise_date_column(weights, "benchmark_weights")
    _check_dates(prices, weights, "benchmark_weights")
    columns = [c for c, dtype in weights.schema.items() if c != "date" and not dtype.is_temporal()]
    unknown = [c for c in columns if c not in assets]
    if unknown:
        raise ValueError(f"benchmark_weights has columns that are not portfolio assets: {unknown}")  # noqa: TRY003
    return _held(weights.with_columns(pl.lit(0.0).alias(a) for a in assets if a not in columns), assets)


class PortfolioAttributionMixin(_PortfolioMembers):
    """Mixin providing tilt/timing attribution properties for Portfolio."""

    if TYPE_CHECKING:
        _tilt_cache: Self | None

        @property
        def profits(self) -> pl.DataFrame:
            """Per-asset profits net of realized costs (defined on `PortfolioNavMixin`)."""
            ...

        @property
        def _return_base(self) -> pl.Series:
            """Capital each period's return is measured against (defined on `PortfolioNavMixin`)."""
            ...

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

    @property
    @cached_in_slot("_tilt_cache")
    def tilt(self) -> Self:
        """Return the 'tilt' portfolio with constant average weights.

        Computes the time-average of each asset's cash position and builds a
        new Portfolio with those constant weights applied across time, on
        every day with a price. An empty position counts as zero in the
        average, and days without a price are left out. Prices and AUM are
        preserved.

        The result is cached after first access so repeated calls are O(1).

        Note:
            Caching is not thread-safe.  Concurrent access from multiple
            threads may trigger redundant computation, but will never produce
            incorrect results because each thread stores the same deterministic
            value.
        """
        const_position = _fill_empty_positions(self.prices, self.cashposition).with_columns(
            pl.col(col).mean() for col in self.assets
        )
        const_position = _clear_unpriced_positions(self.prices, const_position)
        return type(self).from_cash_position(
            self.prices,
            const_position,
            aum=self.aum,
            cost_per_unit=self.cost_per_unit,
            cost_bps=self.cost_bps,
            annual_fee=self.annual_fee,
            compounding=self.compounding,
        )

    @property
    def timing(self) -> Self:
        """Return the 'timing' portfolio capturing deviations from the tilt.

        Constructs weights as original cash positions minus the tilt's
        constant positions, per asset. This isolates timing (alloc-demeaned)
        effects. Prices and AUM are preserved.

        Before costs and fees, and without compounding, the profits of tilt
        and timing add up to the portfolio's profit.
        """
        const_position = self.tilt.cashposition
        position = _fill_empty_positions(self.prices, self.cashposition).with_columns(
            (pl.col(col) - const_position[col]).alias(col) for col in self.assets
        )
        return type(self).from_cash_position(
            self.prices,
            position,
            aum=self.aum,
            cost_per_unit=self.cost_per_unit,
            cost_bps=self.cost_bps,
            annual_fee=self.annual_fee,
            compounding=self.compounding,
        )

    @property
    def tilt_timing_decomp(self) -> pl.DataFrame:
        """Return the portfolio's tilt/timing NAV decomposition.

        When a ``'date'`` column is present the three NAV series are joined on
        it. When data is integer-indexed the frames are stacked horizontally.
        """
        if "date" in self.nav_accumulated.columns:
            nav_portfolio = self.nav_accumulated.select(["date", "NAV_accumulated"])
            nav_tilt = self.tilt.nav_accumulated.select(["date", "NAV_accumulated"])
            nav_timing = self.timing.nav_accumulated.select(["date", "NAV_accumulated"])

            merged_df = nav_portfolio.join(nav_tilt, on="date", how="inner", suffix="_tilt").join(
                nav_timing, on="date", how="inner", suffix="_timing"
            )
        else:
            nav_portfolio = self.nav_accumulated.select(["NAV_accumulated"])
            nav_tilt = self.tilt.nav_accumulated.select(["NAV_accumulated"]).rename(
                {"NAV_accumulated": "NAV_accumulated_tilt"}
            )
            nav_timing = self.timing.nav_accumulated.select(["NAV_accumulated"]).rename(
                {"NAV_accumulated": "NAV_accumulated_timing"}
            )
            merged_df = nav_portfolio.hstack(nav_tilt).hstack(nav_timing)

        merged_df = merged_df.rename(
            {"NAV_accumulated_tilt": "tilt", "NAV_accumulated_timing": "timing", "NAV_accumulated": "portfolio"}
        )
        return merged_df

    # ── Group attribution ─────────────────────────────────────────────────────

    def _group_attribution_arrays(
        self, groups: Mapping[str, str], benchmark_weights: pl.DataFrame | None
    ) -> tuple[list[str], dict[str, np.ndarray]]:
        """Validate the inputs and run the per-period group attribution.

        Args:
            groups: Group label per asset.
            benchmark_weights: Benchmark weights per asset, or None.

        Returns:
            The group labels (excluding cash) and the per-period arrays from
            `jquantstats._group_attribution.attribute`.

        Raises:
            ValueError: If an asset has no group, a group is named ``"cash"``,
                or *benchmark_weights* has columns that are not assets.
            RowCountMismatchError: If *benchmark_weights* and ``prices`` differ
                in height.
            DateMismatchError: If both have dates and these differ.
        """
        assets = self.assets
        labels, membership = _ga.resolve_groups(assets, groups)

        bench = None if benchmark_weights is None else _benchmark_holdings(benchmark_weights, assets, self.prices)

        returns = self.prices.select(pl.col(a).pct_change().fill_null(0.0).fill_nan(0.0) for a in assets).to_numpy()
        returns[~np.isfinite(returns)] = 0.0
        per_period = _ga.attribute(
            membership,
            positions=_held(self.cashposition, assets),
            profits=self.profits.select(assets).to_numpy(),
            base=self._return_base.to_numpy(),
            asset_returns=returns,
            benchmark_weights=bench,
        )
        return labels, per_period

    def group_attribution(
        self, groups: Mapping[str, str], benchmark_weights: pl.DataFrame | None = None
    ) -> pl.DataFrame:
        """Attribute each period's return to groups of assets (sectors, regions, ...).

        Without a benchmark, each group's ``contribution`` is its share of the
        portfolio return. With *benchmark_weights*, the active return is split
        per group into the Brinson-Fachler effects:

        - ``allocation`` = (w_p - w_b) · (r_b,g - R_b): over- or under-weighting
          groups that beat the benchmark,
        - ``selection`` = w_b · (r_p,g - r_b,g): picking better assets within a
          group,
        - ``interaction`` = (w_p - w_b) · (r_p,g - r_b,g): the cross term.

        The uninvested remainder of either book is an implicit ``cash`` group
        earning zero, so both sets of weights sum to one. On every row the
        ``contribution`` column sums to `returns`, and allocation + selection
        + interaction sums to the portfolio return minus the benchmark return.

        Weights on row *t* are the positions held over the period ending at
        *t* (the previous row's), as in `profits`; the same applies to
        *benchmark_weights*, which are given per row like ``cashposition``.

        Args:
            groups: Group label for every asset. Keys for assets the portfolio
                does not hold are ignored. ``"cash"`` is reserved.
            benchmark_weights: Benchmark weight per asset and row, aligned with
                ``prices``. Columns must be portfolio assets; assets missing
                from it get zero weight. If it has dates, these must be the
                same as in ``prices``.

        Returns:
            pl.DataFrame: One row per period and group (cash last), with the
            ``'date'`` column when the portfolio has one, then ``group``,
            ``weight`` and ``contribution``; with a benchmark also
            ``benchmark_weight``, ``benchmark_contribution``, ``allocation``,
            ``selection`` and ``interaction``.

        Raises:
            ValueError: If an asset has no group, a group is named ``"cash"``,
                or *benchmark_weights* has columns that are not assets.
            RowCountMismatchError: If *benchmark_weights* and ``prices`` differ
                in height.
            DateMismatchError: If both have dates and these differ.

        Note:
            Within a long/short group whose net weight is close to zero the
            group return is unstable, so ``selection`` and ``interaction``
            can be individually large with opposite signs. Their sum is
            still meaningful.

        Examples:
            >>> import polars as pl
            >>> from jquantstats.portfolio import Portfolio
            >>> prices = pl.DataFrame({"A": [100.0, 110.0], "B": [50.0, 50.0]})
            >>> pos = pl.DataFrame({"A": [500.0, 500.0], "B": [500.0, 500.0]})
            >>> pf = Portfolio(prices=prices, cashposition=pos, aum=1000.0)
            >>> pf.group_attribution({"A": "tech", "B": "energy"}).filter(pl.col("contribution") != 0)
            shape: (1, 3)
            ┌───────┬────────┬──────────────┐
            │ group ┆ weight ┆ contribution │
            │ ---   ┆ ---    ┆ ---          │
            │ str   ┆ f64    ┆ f64          │
            ╞═══════╪════════╪══════════════╡
            │ tech  ┆ 0.5    ┆ 0.05         │
            └───────┴────────┴──────────────┘
        """
        labels, per_period = self._group_attribution_arrays(groups, benchmark_weights)
        index = self.prices.select("date") if "date" in self.prices.columns else pl.DataFrame()
        return _ga.to_frame(labels, per_period, index)

    def group_attribution_summary(
        self,
        groups: Mapping[str, str],
        benchmark_weights: pl.DataFrame | None = None,
        linking: _ga.Linking = "auto",
    ) -> pl.DataFrame:
        """Summarise `group_attribution` over the whole history, one row per group.

        Weights are averaged over time. Contributions and effects are linked
        across periods:

        - ``"arithmetic"`` sums them. For a fixed-notional book
          (``compounding=False``) returns are profit over a constant AUM, so
          the sums add up exactly to the total profit over AUM.
        - ``"carino"`` (Carino, 1999) scales each period by
          ``ln(1+R_t)/R_t`` relative to the whole-history factor, so the
          linked figures add up to the *compounded* return (or, for the
          effects, the compounded active return). This is the consistent
          choice for a compounding book.
        - ``"auto"`` (default) picks ``"carino"`` when the portfolio is
          compounding and ``"arithmetic"`` otherwise.

        Args:
            groups: Group label for every asset; see `group_attribution`.
            benchmark_weights: Benchmark weights; see `group_attribution`.
            linking: How to combine periods: ``"auto"``, ``"arithmetic"`` or
                ``"carino"``.

        Returns:
            pl.DataFrame: One row per group (cash last) with the same value
            columns as `group_attribution`, without the date.

        Raises:
            ValueError: If *linking* is not recognised, or for the reasons
                listed on `group_attribution`.
        """
        if linking not in ("auto", "arithmetic", "carino"):
            raise ValueError(f"linking must be 'auto', 'arithmetic' or 'carino', got {linking!r}")  # noqa: TRY003
        if linking == "auto":
            linking = "carino" if self.compounding else "arithmetic"
        labels, per_period = self._group_attribution_arrays(groups, benchmark_weights)
        return _ga.to_frame(labels, _ga.summarise(per_period, linking), None)
