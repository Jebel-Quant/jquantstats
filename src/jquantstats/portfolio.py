"""Portfolio analytics class for quant finance.

This module provides `Portfolio`, a frozen dataclass that stores the
raw portfolio inputs (prices, cash positions, AUM) and exposes both the
derived data series and the full analytics / visualisation suite.

The class is composed from focused mixin modules:

- `PortfolioNavMixin` — NAV & returns chain
- `PortfolioAttributionMixin` — tilt/timing attribution
- `PortfolioTurnoverMixin` — turnover analytics
- `PortfolioCostMixin` — cost analysis
- `PortfolioTransformMixin` — range/lag/smoothing transforms & correlation
- `PortfolioConstructorMixin` — `from_risk_position` / `from_position` / `from_weights` factories

Public API is unchanged:

- Derived data series — `profits`, `profit`, `nav_accumulated`,
  `returns`, `monthly`, `nav_compounded`, `highwater`,
  `drawdown`, `all`
- Lazy composition accessors — `stats`, `plots`, `report`, `data`, `as_data`
- Portfolio transforms — `truncate`, `lag`, `smoothed_holding`
- Attribution — `tilt`, `timing`, `tilt_timing_decomp`
- Turnover analysis — `turnover`, `turnover_weekly`, `turnover_summary`
- Cost analysis — `cost_adjusted_returns`, `trading_cost_impact`, `deduct_management_fee`
- Utility — `correlation`
"""

import dataclasses
from datetime import date, datetime
from typing import Self, cast

import polars as pl

from ._cache import cached_in_slot
from ._cost_model import CostModel, _validate_cost
from ._plots import PortfolioPlots
from ._portfolio_alignment import _align_to_prices
from ._portfolio_assets import _check_assets
from ._portfolio_attribution import PortfolioAttributionMixin
from ._portfolio_constructors import PortfolioConstructorMixin, _evaluate_position_expr, _validate_aum
from ._portfolio_cost import PortfolioCostMixin, _check_realized_costs
from ._portfolio_dates import _DATE_COLUMN, _asset_columns, _check_dates, _normalise_date_column
from ._portfolio_nav import PortfolioNavMixin
from ._portfolio_transform import PortfolioTransformMixin
from ._portfolio_turnover import PortfolioTurnoverMixin
from ._portfolio_units import PortfolioUnitsMixin
from ._price_gaps import _clear_unpriced_positions, _fill_portfolio_prices
from ._reports import Report
from ._stats import Stats as Stats
from ._utils import PortfolioUtils as PortfolioUtils
from .data import Data as Data
from .exceptions import (
    CapitalLostError,
    InvalidCashPositionTypeError,
    InvalidPricesTypeError,
    MissingReturnsColumnError,
    RowCountMismatchError,
    UncleanSeriesError,
)

# Slot fields used as lazy caches; __post_init__ initialises each to None and
# `cached_in_slot` fills them on first property access.
_CACHE_SLOTS = (
    "_data_bridge",
    "_stats_cache",
    "_plots_cache",
    "_report_cache",
    "_utils_cache",
    "_profits_cache",
    "_returns_cache",
    "_tilt_cache",
    "_turnover_cache",
)

# A NAV this small, as a fraction of the capital, is zero up to rounding.
_NO_CAPITAL = 1e-12


@dataclasses.dataclass(frozen=True, slots=True)
class Portfolio(
    PortfolioNavMixin,
    PortfolioAttributionMixin,
    PortfolioTurnoverMixin,
    PortfolioCostMixin,
    PortfolioTransformMixin,
    PortfolioUnitsMixin,
    PortfolioConstructorMixin,
):
    """Portfolio analytics class for quant finance.

    Stores the three raw inputs — cash positions, prices, and AUM — and
    exposes the standard derived data series, analytics facades, transforms,
    and attribution tools.

    Derived data series:

    - `profits` — per-asset daily cash P&L
    - `profit` — aggregate daily portfolio profit
    - `nav_accumulated` — cumulative additive NAV
    - `nav_compounded` — compounded NAV
    - `returns` — daily returns (profit / AUM, or / previous NAV when ``compounding``)
    - `monthly` — monthly compounded returns
    - `highwater` — running high-water mark
    - `drawdown` — drawdown from high-water mark
    - `all` — merged view of all derived series

    - Lazy composition accessors: `stats`, `plots`, `report`, `data`,
      `as_data` (the same bridge over a derived returns frame)
    - Portfolio transforms: `truncate`, `lag`,
      `smoothed_holding`
    - Attribution: `tilt`, `timing`, `tilt_timing_decomp`
    - Turnover: `turnover`, `turnover_weekly`,
      `turnover_summary`
    - Share-count view: `units`, `equity`, `trades_units`,
      `trades_currency`, `weights` — all derived from cash positions and
      prices, so they are available however the portfolio was constructed
    - Cost analysis: `cost_adjusted_returns`,
      `trading_cost_impact`, `deduct_management_fee`
    - Utility: `correlation`

    Attributes:
        cashposition: Polars DataFrame of positions per asset over time.  Any
            temporal column is present as ``'date'`` — see *Date column* below.
            Dates of ``prices`` without a position are filled with the last one.
            Positions are null on days on which the asset has no price.
        prices: Polars DataFrame of prices per asset over time.  Any temporal
            column is present as ``'date'`` — see *Date column* below.
        aum: Assets under management used as base NAV offset.
        compounding: When False (the default), `returns` divides each period's
            profit by the constant ``aum`` — the convention for a book traded at
            a fixed notional.  When True, it divides by the previous period's
            NAV, the convention for a book whose positions are sized off its
            own, compounding NAV (see `from_weights`).  Turnover and the
            investment ratio follow the same denominator.
        realized_costs: Optional per-asset trading costs actually paid on each
            row, in currency and aligned with ``prices``.  When present they
            are deducted from `profits`, so NAV and returns are net of them.
            `from_weights` fills this from its simulation; transforms that
            change the positions (`lag`, `smoothed_holding`, `tilt`,
            `timing`) drop it, because those costs belong to the original
            trades.

    Analytics facades
    -----------------
    - ``.stats``   : delegates to the legacy ``Stats`` pipeline via ``.data``; all 50+ metrics available.
    - ``.plots``   : portfolio-specific ``Plots``; NAV overlays, lead-lag IR, rolling Sharpe/vol, heatmaps.
    - ``.report``  : HTML ``Report``; self-contained portfolio performance report.
    - ``.data``    : bridge to the legacy ``Data`` / ``Stats`` / ``DataPlots`` pipeline.
    - ``.as_data(frame)`` : the same bridge over a *derived* returns frame — cost-adjusted,
      fee-deducted, or hand-built. Prefer it over ``Data.from_returns(frame)``, which would
      also treat the ``'profit'`` and ``'NAV_accumulated'`` columns as assets.

    ``.plots`` and ``.report`` are intentionally *not* delegated to the legacy path: the legacy
    path operates on a bare returns series, while the analytics path has access to raw prices,
    positions, and AUM for richer portfolio-specific visualisations.

    Cost models
    -----------
    Two independent cost models are provided. They are not interchangeable:

    **Model A — position-delta (stateful, set at construction):**
        ``cost_per_unit: float``  — one-way cost per unit traded (e.g. 0.01 per share).
        Used by ``.position_delta_costs`` and ``.net_cost_nav``.
        Best for: equity portfolios where cost scales with shares traded.

    **Model B — turnover-bps (stateless, passed at call time):**
        ``cost_bps: float``  — one-way cost in basis points of AUM turnover (e.g. 5 bps).
        Used by ``.cost_adjusted_returns(cost_bps)`` and ``.trading_cost_impact(max_bps)``.
        Best for: macro / fund-of-funds portfolios where cost scales with notional traded.

    **Management fee (flat annual, set at construction or passed at call time):**
        ``annual_fee: float``  — flat annual management fee as a fraction of AUM (e.g. 0.0085 for 85 bps p.a.).
        Used by ``.deduct_management_fee(annual_fee)``.
        The fee accrues pro-rata per calendar day (``annual_fee * days / 365``), so weekends and
        holidays are charged to the next trading day and the deduction sums to ``annual_fee`` over a
        full year.  Cost and fee deductions compose linearly in any order.

    To sweep a range of cost assumptions use ``trading_cost_impact(max_bps=20)`` (Model B).
    To compute a net-NAV curve set ``cost_per_unit`` at construction and read ``.net_cost_nav`` (Model A).

    Date column
    -----------
    The date axis is identified internally by the name ``date``, so a temporal column
    (``pl.Date`` or ``pl.Datetime``) under any other label — ``'Date'``, ``'timestamp'`` —
    is **renamed to ``date`` at construction**.  ``prices`` and ``cashposition`` therefore
    report ``date`` rather than the caller's original name, and every date-dependent
    feature works regardless of what the input column was called.

    Only genuinely temporal columns are normalised: a date column still held as strings
    is left as-is and the portfolio is treated as integer-indexed.  Parse it first
    (``pl.col("Date").str.to_date()``) to get a temporal axis.  When a frame contains
    several temporal columns and none is named ``date``, the first is renamed.

    Most analytics work with or without a date column. The following features require a
    temporal ``date`` column:

    - ``portfolio.plots.correlation_heatmap()``
    - ``portfolio.plots.lead_lag_ir_plot()``
    - ``stats.monthly_win_rate()``      — returns NaN per column when no date is present
    - ``stats.annual_breakdown()``      — raises ``ValueError`` when no date is present
    - ``stats.max_drawdown_duration()`` — returns period count (int) instead of days

    Portfolios without a ``date`` column (integer-indexed) are fully supported for
    NAV, returns, Sharpe, drawdown, cost analytics, and most rolling metrics.

    Examples:
        >>> import polars as pl
        >>> from datetime import date
        >>> prices = pl.DataFrame({"date": [date(2020, 1, 1), date(2020, 1, 2)], "A": [100.0, 110.0]})
        >>> pos = pl.DataFrame({"date": [date(2020, 1, 1), date(2020, 1, 2)], "A": [1000.0, 1000.0]})
        >>> pf = Portfolio(prices=prices, cashposition=pos, aum=1e6)
        >>> pf.assets
        ['A']
    """

    cashposition: pl.DataFrame
    prices: pl.DataFrame
    aum: float
    cost_per_unit: float = 0.0
    cost_bps: float = 0.0
    annual_fee: float = 0.0
    compounding: bool = False
    realized_costs: pl.DataFrame | None = None

    # ── Internal cache fields ─────────────────────────────────────────────────
    # All cache fields are initialised to ``None`` in ``__post_init__`` via
    # ``object.__setattr__`` (required for frozen dataclasses) and populated
    # lazily on first property access.
    #
    # Lifecycle:
    #   - Initialised: ``__post_init__`` sets every field to ``None``.
    #   - Populated: each property computes its value on the first call and
    #     writes it back via ``object.__setattr__``.
    #   - Invalidation: not required — ``Portfolio`` is a *frozen* dataclass,
    #     so its inputs never change and all derived values remain valid for the
    #     lifetime of the instance.
    _data_bridge: "Data | None" = dataclasses.field(init=False, repr=False, compare=False, hash=False)
    _stats_cache: "Stats | None" = dataclasses.field(init=False, repr=False, compare=False, hash=False)
    _plots_cache: "PortfolioPlots | None" = dataclasses.field(init=False, repr=False, compare=False, hash=False)
    _report_cache: "Report | None" = dataclasses.field(init=False, repr=False, compare=False, hash=False)
    _utils_cache: "PortfolioUtils | None" = dataclasses.field(init=False, repr=False, compare=False, hash=False)
    _profits_cache: "pl.DataFrame | None" = dataclasses.field(init=False, repr=False, compare=False, hash=False)
    _returns_cache: "pl.DataFrame | None" = dataclasses.field(init=False, repr=False, compare=False, hash=False)
    _tilt_cache: "Portfolio | None" = dataclasses.field(init=False, repr=False, compare=False, hash=False)
    _turnover_cache: "pl.DataFrame | None" = dataclasses.field(init=False, repr=False, compare=False, hash=False)

    @staticmethod
    def _build_data_bridge(ret: pl.DataFrame) -> "Data":
        """Build a `Data` bridge from a returns frame.

        Narrows *ret* to its ``'returns'`` column and splits out ``'date'`` (if
        present) into the index.  The narrowing is the whole point: the
        portfolio's returns-shaped frames also carry ``'profit'`` and
        ``'NAV_accumulated'``, and passing those to `Data` would have it treat a
        cash P&L series and a NAV level as two further "assets".

        The date column is matched literally after a
        `_normalise_date_column` pass, so a caller-supplied frame whose dates
        arrived as ``'Date'`` is handled too; the positional-index fallback is
        reached only by a frame that genuinely has no temporal column.

        Args:
            ret: Returns DataFrame with a ``'returns'`` column, optionally with
                a date column and any number of columns to ignore.

        Returns:
            A `Data` instance backed by the ``'returns'`` column of *ret*.

        Raises:
            MissingReturnsColumnError: If *ret* has no ``'returns'`` column.
        """
        if "returns" not in ret.columns:
            raise MissingReturnsColumnError(ret.columns)
        ret = _normalise_date_column(ret, "returns")
        returns_only = ret.select("returns")
        if _DATE_COLUMN in ret.columns:
            return Data(returns=returns_only, index=ret.select(_DATE_COLUMN))
        return Data(returns=returns_only, index=pl.DataFrame({"index": list(range(ret.height))}))

    def __post_init__(self) -> None:
        """Validate input types, shapes, and parameters, and normalise the date column."""
        if not isinstance(self.prices, pl.DataFrame):
            raise InvalidPricesTypeError(type(self.prices).__name__)
        if not isinstance(self.cashposition, pl.DataFrame):
            raise InvalidCashPositionTypeError(type(self.cashposition).__name__)
        _validate_cost("cost_per_unit", self.cost_per_unit)
        # Canonicalise the date axis before anything downstream looks for it; the
        # mixins match ``'date'`` by name, so this must happen on every
        # construction path, including a direct ``Portfolio(...)`` call.
        object.__setattr__(self, "prices", _normalise_date_column(self.prices, "prices"))
        object.__setattr__(self, "cashposition", _align_to_prices(self.prices, self.cashposition, "cashposition"))
        if self.realized_costs is not None:
            object.__setattr__(self, "realized_costs", _normalise_date_column(self.realized_costs, "realized_costs"))
            if self.realized_costs.shape[0] != self.prices.shape[0]:
                raise RowCountMismatchError(self.prices.shape[0], self.realized_costs.shape[0], "realized_costs")
        _validate_aum(self.aum)
        if self.realized_costs is not None:
            _check_dates(self.prices, self.realized_costs, "realized_costs")
            _check_realized_costs(self.prices, self.realized_costs)
        _check_assets(self.prices, self.cashposition, "cashposition")
        object.__setattr__(self, "cashposition", _clear_unpriced_positions(self.prices, self.cashposition))
        for slot in _CACHE_SLOTS:
            object.__setattr__(self, slot, None)

    def _date_range(self) -> tuple[int, date | datetime | None, date | datetime | None]:
        """Return (rows, start, end) for the portfolio's returns series.

        ``start`` and ``end`` are ``None`` when there is no ``'date'`` column.
        """
        ret = self.returns
        rows = ret.height
        if "date" in ret.columns:
            return rows, cast(date | None, ret["date"].min()), cast(date | None, ret["date"].max())
        return rows, None, None

    @property
    def cost_model(self) -> CostModel:
        """Return the active cost model as a `CostModel` instance.

        Returns:
            A `CostModel` whose ``cost_per_unit`` and ``cost_bps`` fields
            reflect the values stored on this portfolio.
        """
        return CostModel(cost_per_unit=self.cost_per_unit, cost_bps=self.cost_bps)

    def __repr__(self) -> str:
        """Return a string representation of the Portfolio object."""
        rows, start, end = self._date_range()
        if start is not None:
            return f"Portfolio(assets={self.assets}, rows={rows}, start={start}, end={end})"
        return f"Portfolio(assets={self.assets}, rows={rows})"

    def describe(self) -> pl.DataFrame:
        """Return a tidy summary of shape, date range and asset names.

        Returns:
        -------
        pl.DataFrame
            One row per asset with columns: asset, start, end, rows.

        Examples:
            >>> import polars as pl
            >>> from datetime import date
            >>> prices = pl.DataFrame({"date": [date(2020, 1, 1), date(2020, 1, 2)], "A": [100.0, 110.0]})
            >>> pos = pl.DataFrame({"date": [date(2020, 1, 1), date(2020, 1, 2)], "A": [1000.0, 1000.0]})
            >>> pf = Portfolio(prices=prices, cashposition=pos, aum=1e6)
            >>> df = pf.describe()
            >>> list(df.columns)
            ['asset', 'start', 'end', 'rows']
        """
        rows, start, end = self._date_range()
        return pl.DataFrame(
            {
                "asset": self.assets,
                "start": [start] * len(self.assets),
                "end": [end] * len(self.assets),
                "rows": [rows] * len(self.assets),
            }
        )

    # ── Factory classmethods ──────────────────────────────────────────────────

    @classmethod
    def from_cash_position(
        cls,
        prices: pl.DataFrame,
        cash_position: pl.DataFrame | pl.Expr,
        aum: float,
        cost_per_unit: float = 0.0,
        cost_bps: float = 0.0,
        cost_model: CostModel | None = None,
        annual_fee: float = 0.0,
        compounding: bool = False,
        realized_costs: pl.DataFrame | None = None,
        max_gap: int = 0,
    ) -> Self:
        """Create a Portfolio directly from cash positions aligned with prices.

        Args:
            prices: Price levels per asset over time.  A temporal column is
                normalised to ``'date'`` at construction, whatever it was named.
            cash_position: Cash exposure per asset over time, either as a
                DataFrame or as a Polars expression evaluated against *prices*.
                May have fewer dates than *prices*: a date without a row keeps
                the last cash position.  Before the first row nothing is held.
            aum: Assets under management used as the base NAV offset.
            cost_per_unit: One-way trading cost per unit (share) traded.
                Defaults to 0.0 (no cost).  Ignored when *cost_model* is given.
            cost_bps: One-way trading cost in basis points of AUM turnover.
                Defaults to 0.0 (no cost).  Ignored when *cost_model* is given.
            cost_model: Optional `CostModel`
                instance.  When supplied, its ``cost_per_unit`` and
                ``cost_bps`` values take precedence over the individual
                parameters above.
            annual_fee: Flat annual management fee as a fraction of AUM
                (e.g. 0.0085 for 85 bps p.a.).  Defaults to 0.0 (no fee).
                Used as the default by `deduct_management_fee`.
            compounding: Measure returns against the previous period's NAV
                instead of the constant *aum*.  Defaults to False.
            realized_costs: Optional per-asset trading costs actually paid on
                each row, in currency, deducted from `profits`.  Must not be
                negative.  An asset without a column has no costs.  Defaults to
                None (no realised costs).
            max_gap: The longest gap in the prices of an asset to fill, as the
                number of consecutive missing prices.  The last price is
                carried forward.  A longer gap is not filled at all, nor are
                missing prices before the first or after the last one.
                Defaults to 0, which fills nothing.
                A missing *position* still counts as zero: if
                *cash_position* was computed from the prices with the gap, fill
                them first, or use `from_position`.

        Returns:
            A Portfolio instance with the provided cash positions.

        Raises:
            PositionExprColumnError: If *cash_position* is an expression that
                creates columns not present in *prices* (e.g. via ``.alias``);
                such expressions leave the original asset columns untouched,
                silently treating raw prices as positions.
            AssetMismatchError: If *prices* and *cash_position* have different
                assets, an expression does not cover every asset, or there are
                *realized_costs* for an asset without prices.
            ValueError: If a value in *realized_costs* is NaN, infinite or
                negative.
        """
        prices = _fill_portfolio_prices(prices, max_gap)
        if isinstance(cash_position, pl.Expr):
            cash_position = _evaluate_position_expr(prices, cash_position, "cash_position")
        if cost_model is not None:
            cost_per_unit = cost_model.cost_per_unit
            cost_bps = cost_model.cost_bps
        return cls(
            prices=prices,
            cashposition=cash_position,
            aum=aum,
            cost_per_unit=cost_per_unit,
            cost_bps=cost_bps,
            annual_fee=annual_fee,
            compounding=compounding,
            realized_costs=realized_costs,
        )

    # ── Internal helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _assert_clean_series(series: pl.Series, name: str = "") -> None:
        """Raise `UncleanSeriesError` if *series* contains nulls or non-finite values.

        Args:
            series: The series to validate.
            name: Optional series name included in the error message.

        Raises:
            UncleanSeriesError: If the series contains null or non-finite values.
        """
        if series.null_count() != 0:
            raise UncleanSeriesError(name, "null")
        if not series.is_finite().all():
            raise UncleanSeriesError(name, "non-finite")

    # ── Core data properties ───────────────────────────────────────────────────

    @property
    def assets(self) -> list[str]:
        """List the asset column names from prices (numeric columns).

        Returns:
            list[str]: Names of the numeric columns in prices, without the
            date column, which may hold row numbers.
        """
        return _asset_columns(self.prices)

    # ── Lazy composition accessors ─────────────────────────────────────────────

    @property
    @cached_in_slot("_data_bridge")
    def data(self) -> "Data":
        """Build a legacy `Data` object from this portfolio's returns.

        This bridges the two entry points: ``Portfolio`` compiles the NAV curve from
        prices and positions; the returned `Data` object
        gives access to the full legacy analytics pipeline (``data.stats``,
        ``data.plots``, ``data.reports``).

        Returns:
            `Data`: A Data object whose ``returns`` column
            is the portfolio's daily return series and whose ``index`` holds the date
            column (or a synthetic integer index for date-free portfolios).

        Examples:
            >>> import polars as pl
            >>> from datetime import date
            >>> prices = pl.DataFrame({"date": [date(2020, 1, 1), date(2020, 1, 2)], "A": [100.0, 110.0]})
            >>> pos = pl.DataFrame({"date": [date(2020, 1, 1), date(2020, 1, 2)], "A": [1000.0, 1000.0]})
            >>> pf = Portfolio(prices=prices, cashposition=pos, aum=1e6)
            >>> d = pf.data
            >>> "returns" in d.returns.columns
            True

        Raises:
            CapitalLostError: If the portfolio's NAV reaches zero or below.
        """
        return self.as_data()

    def as_data(self, returns: pl.DataFrame | None = None) -> "Data":
        """Bridge a returns-shaped frame into a `Data` object.

        `data` is the same bridge hardwired to `returns`.  Use this
        method when the series you want analysed is a *derived* one — the output
        of `cost_adjusted_returns`, `deduct_management_fee`, or any frame you
        built yourself — so it reaches `Stats` through the same narrowing the
        `data` property uses.

        Building the `Data` by hand is the trap this exists to close:
        the portfolio's returns-shaped frames carry ``'profit'`` and
        ``'NAV_accumulated'`` alongside ``'returns'``, and
        ``Data.from_returns(pf.returns)`` therefore reports a Sharpe ratio for
        the cash P&L series and the NAV level as if they were two more assets.
        This method keeps only ``'returns'``.

        Args:
            returns: Frame with a ``'returns'`` column, optionally a date
                column, and any number of other columns (which are ignored).
                Defaults to `returns`.

        Returns:
            `Data`: A Data object over the single return series, indexed by the
            frame's date column when it has one and by row position otherwise.

        Raises:
            MissingReturnsColumnError: If *returns* has no ``'returns'`` column.
            CapitalLostError: If the returns use up the whole capital, so that
                the NAV reaches zero or below.

        Examples:
            >>> import polars as pl
            >>> from datetime import date
            >>> _d = [date(2020, 1, 1), date(2020, 1, 2), date(2020, 1, 3)]
            >>> prices = pl.DataFrame({"date": _d, "A": [100.0, 110.0, 121.0]})
            >>> pos = pl.DataFrame({"date": _d, "A": [1000.0, 1000.0, 1000.0]})
            >>> pf = Portfolio(prices=prices, cashposition=pos, aum=1e6, cost_bps=5.0)
            >>> net = pf.as_data(pf.cost_adjusted_returns())
            >>> net.returns.columns
            ['returns']
        """
        data = Portfolio._build_data_bridge(self.returns if returns is None else returns)
        self._require_capital(data)
        return data

    def _require_capital(self, data: "Data") -> None:
        """Reject returns whose NAV reaches zero or below.

        Args:
            data: A single return series on this portfolio's capital base.

        Raises:
            CapitalLostError: If the NAV implied by the returns is ever zero
                or below.
        """
        returns = data.returns["returns"].cast(pl.Float64).fill_nan(None).fill_null(0.0)
        # Returns on a constant aum add up; returns on the previous NAV compound.
        nav = (1.0 + returns).cum_prod() if self.compounding else 1.0 + returns.cum_sum()
        lost = (nav <= _NO_CAPITAL).arg_max()
        if lost is not None and nav[lost] <= _NO_CAPITAL:
            raise CapitalLostError(data.index.to_series(0)[lost])

    @property
    @cached_in_slot("_stats_cache")
    def stats(self) -> "Stats":
        """Return a Stats object built from the portfolio's daily returns.

        Delegates to the legacy `Stats` pipeline via
        `data`, so all analytics (Sharpe, drawdown, summary, etc.) are
        available through the shared implementation.

        The result is cached after first access so repeated calls are O(1).

        Raises:
            CapitalLostError: If the portfolio's NAV reaches zero or below,
                which leaves statistics undefined.
        """
        return self.data.stats

    @property
    @cached_in_slot("_plots_cache")
    def plots(self) -> PortfolioPlots:
        """Convenience accessor returning a PortfolioPlots facade for this portfolio.

        Use this to create Plotly visualizations such as snapshots, lagged
        performance curves, and lead/lag IR charts.

        Returns:
            `PortfolioPlots`: Helper object with
            plotting methods.

        The result is cached after first access so repeated calls are O(1).
        """
        return PortfolioPlots(self)

    @property
    @cached_in_slot("_report_cache")
    def report(self) -> Report:
        """Convenience accessor returning a Report facade for this portfolio.

        Use this to generate a self-contained HTML performance report
        containing statistics tables and interactive charts.

        Returns:
            `Report`: Helper object with
            report methods.

        The result is cached after first access so repeated calls are O(1).
        """
        return Report(self)

    @property
    @cached_in_slot("_utils_cache")
    def utils(self) -> "PortfolioUtils":
        """Convenience accessor returning a PortfolioUtils facade for this portfolio.

        Use this for common data transformations such as converting returns to
        prices, computing log returns, rebasing, aggregating by period, and
        computing exponential standard deviation.

        Returns:
            `PortfolioUtils`: Helper object with
            utility transform methods.

        The result is cached after first access so repeated calls are O(1).
        """
        return PortfolioUtils(self)
