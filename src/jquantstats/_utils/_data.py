"""Utility methods for Data objects — the jquantstats equivalent of qs.utils."""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable
from numbers import Integral

import numpy as np
import polars as pl

from jquantstats._protocol import DataLike

from .._compounding import check_compoundable
from .._periods import aggregate_periods, period_interval, period_return, require_dates, resolve_periods
from .._windows import rolling_mean, rolling_std
from ..exceptions import NonPositiveWindowError

__all__ = ["DataUtils"]


def _require_window(window: int) -> None:
    """Raise unless *window* is a positive integer."""
    if not isinstance(window, Integral) or window <= 0:
        raise NonPositiveWindowError("window")


class DataUtils:
    """Utility transforms and conversions for financial returns data.

    Mirrors the public API of ``quantstats.utils`` but operates on Polars
    DataFrames and integrates with `Data` via the
    ``data.utils`` property.
    """

    __slots__ = ("_data",)

    def __init__(self, data: DataLike) -> None:
        self._data = data

    def __repr__(self) -> str:
        """Return a string representation of the DataUtils object."""
        return f"DataUtils(assets={list(self._data.returns.columns)})"

    # ── helpers ───────────────────────────────────────────────────────────────

    def _combined(self) -> pl.DataFrame:
        """Return index hstacked with returns (no benchmark)."""
        return pl.concat([self._data.index, self._data.returns], how="horizontal_extend")

    def _asset_cols(self) -> list[str]:
        """Return the asset column names from returns (excluding benchmark)."""
        return list(self._data.returns.columns)

    def _require_temporal_index(self, method: str) -> str:
        """Raise DatesRequiredError if the index has no dates, else return the name of the date column."""
        date_col = self._data.date_col[0]
        require_dates(self._data.index[date_col], method)
        return date_col

    # ── public API ────────────────────────────────────────────────────────────

    def to_prices(self, base: float = 1e5) -> pl.DataFrame:
        """Convert returns to a cumulative price series.

        Computes ``base * prod(1 + r_t)`` for each asset column, matching the
        behaviour of ``quantstats.utils.to_prices``.

        Args:
            base: Starting value for the price series.  Defaults to ``1e5``.

        Returns:
            DataFrame with the same date column (if present) and one price
            column per asset.

        """
        asset_cols = self._asset_cols()
        check_compoundable(self._combined(), asset_cols)
        return self._combined().with_columns(
            [(pl.col(c).fill_null(0.0) + 1.0).cum_prod().mul(base).alias(c) for c in asset_cols]
        )

    def to_log_returns(self) -> pl.DataFrame:
        """Convert simple returns to log returns: ``ln(1 + r)``.

        Matches ``quantstats.utils.to_log_returns``.

        Returns:
            DataFrame with the same columns as the input returns, values
            replaced by their log-return equivalents.

        """
        asset_cols = self._asset_cols()
        check_compoundable(self._combined(), asset_cols)
        return self._combined().with_columns(
            [(pl.col(c).fill_null(0.0) + 1.0).log(base=math.e).alias(c) for c in asset_cols]
        )

    def to_volatility_adjusted_returns(
        self,
        window: int = 60,
        vol_estimator: Callable[[pl.Expr], pl.Expr] | None = None,
    ) -> pl.DataFrame:
        """Convert simple returns to volatility adjusted returns.

        Divides each return by a lagged volatility estimate to avoid
        look-ahead bias: ``vol_adjusted_r_t = r_t / vol(r_{t-1})``.

        By default the volatility estimate is the standard deviation of the
        returns that exist in the last *window* rows.  Pass *vol_estimator* to
        override with any function that maps a ``pl.Expr`` to a
        ``pl.Expr`` (e.g. an EWMA standard deviation).

        Matches ``quantstats.utils.to_volatility_adjusted_returns``.

        Args:
            window: Rolling lookback for the default volatility
                estimator.  Ignored when *vol_estimator* is provided.
                Defaults to ``60``.
            vol_estimator: A callable ``(pl.Expr) -> pl.Expr`` that
                produces a volatility series from a returns expression.
                Defaults to ``None`` (a rolling standard deviation).

        Returns:
            DataFrame with the same columns as the input returns, values
            replaced by their volatility adjusted equivalents.

        Raises:
            ValueError: If *window* is not a positive integer.

        """
        _require_window(window)
        if vol_estimator is None:

            def vol_estimator(expr: pl.Expr) -> pl.Expr:
                """Return rolling standard deviation over *window*."""
                return rolling_std(expr, window)

        asset_cols = self._asset_cols()
        return self._combined().with_columns([pl.col(c) / vol_estimator(pl.col(c)).shift(1) for c in asset_cols])

    def log_returns(self) -> pl.DataFrame:
        """Alias for `to_log_returns`.

        Matches ``quantstats.utils.log_returns``.

        Returns:
            DataFrame of log returns.

        """
        return self.to_log_returns()

    def rebase(self, base: float = 100.0) -> pl.DataFrame:
        """Normalise the returns as a price series that starts at *base*.

        Converts returns to prices via `to_prices` and then rescales
        each column so its first observation equals *base* exactly, matching
        the behaviour of ``quantstats.utils.rebase``.

        Args:
            base: Target starting value.  Defaults to ``100.0``.

        Returns:
            DataFrame with price columns anchored to *base* at t = 0.

        """
        prices_df = self.to_prices(base=1.0)
        asset_cols = self._asset_cols()
        return prices_df.with_columns([(pl.col(c) / pl.col(c).first() * base).alias(c) for c in asset_cols])

    def winsorise(self, window: int = 7, n_sigma: float = 3.0) -> pl.DataFrame:
        """Winsorise returns by clipping to within *n_sigma* rolling standard deviations.

        For each asset column, values outside
        ``rolling_mean ± n_sigma * rolling_std`` (computed over the returns
        that exist in the last *window* rows) are clipped to the respective bound.

        Args:
            window: Rolling lookback for mean and standard deviation.
                Defaults to ``7``.
            n_sigma: Number of standard deviations for the clip bounds.
                Defaults to ``3.0``.

        Returns:
            DataFrame with the same columns as the input returns, extreme
            values clipped.

        Raises:
            ValueError: If *window* is not a positive integer, or *n_sigma* is
                negative or NaN.
        """
        _require_window(window)
        if not n_sigma >= 0:
            raise ValueError(f"n_sigma must not be negative or NaN, got {n_sigma}")  # noqa: TRY003
        asset_cols = self._asset_cols()
        df = self._combined()
        exprs = []
        for c in asset_cols:
            col = pl.col(c)
            r_mean = rolling_mean(col, window).shift(1)
            r_std = rolling_std(col, window).shift(1)
            lower = r_mean - n_sigma * r_std
            upper = r_mean + n_sigma * r_std
            exprs.append(col.clip(lower_bound=lower, upper_bound=upper).alias(c))
        return df.with_columns(exprs)

    def group_returns(self, period: str = "1mo", compounded: bool = True) -> pl.DataFrame:
        """Aggregate returns by a calendar period.

        Requires a temporal (Date/Datetime) index; raises
        `DatesRequiredError` for integer-indexed data.

        Args:
            period: Aggregation period, as a Polars interval (``"1d"``,
                ``"1w"``, ``"1mo"``, ``"3mo"``, ``"1y"``, or any other such as
                ``"2w"``), a word (``"daily"``, ``"weekly"``, ``"monthly"``,
                ``"quarterly"``, ``"yearly"`` / ``"annual"``) or a
                pandas-style name (``"W"``, ``"ME"``, ``"QE"``, ``"YE"``).
                Defaults to ``"1mo"`` (monthly).
            compounded: When ``True`` (default) compound the returns
                ``prod(1 + r) - 1``; when ``False`` sum them.

        Returns:
            DataFrame with one row per period and one column per asset.  Each
            period is dated with its last date in the data, and is empty for an
            asset without any return in it.

        Raises:
            ValueError: If *period* is not one of these.
            DatesRequiredError: If the data has no dates.

        """
        date_col = self._require_temporal_index("group_returns")
        interval = period_interval(period)
        asset_cols = self._asset_cols()

        if compounded:
            check_compoundable(self._combined(), asset_cols)
        totals = [period_return(c, compounded=compounded) for c in asset_cols]
        return aggregate_periods(self._combined().sort(date_col), date_col, interval, totals)

    def aggregate_returns(self, period: str = "1mo", compounded: bool = True) -> pl.DataFrame:
        """Alias for `group_returns`.

        Matches ``quantstats.utils.aggregate_returns``.

        Args:
            period: Aggregation period.  See `group_returns` for accepted values.
            compounded: Whether to compound returns.  Defaults to ``True``.

        Returns:
            DataFrame with one row per period and one column per asset.

        """
        return self.group_returns(period=period, compounded=compounded)

    def to_excess_returns(self, rf: float = 0.0, nperiods: int | None = None) -> pl.DataFrame:
        """Subtract a risk-free rate from returns.

        When *nperiods* is supplied the annual *rf* is converted to a
        per-period rate via ``(1 + rf)^(1/nperiods) - 1``, matching
        ``quantstats.utils.to_excess_returns``.

        Args:
            rf: Annual risk-free rate as a decimal (e.g. ``0.05`` for 5 %).
                Defaults to ``0.0``.
            nperiods: Number of return periods per year used to convert *rf*
                to a per-period rate.  When ``None`` *rf* is applied as-is.

        Returns:
            DataFrame of excess returns with the same columns as the input.

        Raises:
            ValueError: If *nperiods* is not positive and finite.

        """
        rf_per_period = rf
        if nperiods is not None:
            rf_per_period = (1.0 + rf) ** (1.0 / resolve_periods(nperiods, 1.0, "nperiods")) - 1.0
        asset_cols = self._asset_cols()
        return self._combined().with_columns([(pl.col(c) - rf_per_period).alias(c) for c in asset_cols])

    def exponential_stdev(self, window: int = 30, is_halflife: bool = False) -> pl.DataFrame:
        """Compute the exponentially weighted standard deviation of returns.

        Matches ``quantstats.utils.exponential_stdev``.  Uses Polars
        ``ewm_std`` under the hood.

        Args:
            window: Span (default) or half-life (when *is_halflife* is
                ``True``) of the exponential decay.  Defaults to ``30``.
            is_halflife: When ``True`` *window* is interpreted as the
                half-life; otherwise it is the EWMA span.  Defaults to
                ``False``.

        Returns:
            DataFrame of rolling EWMA standard deviations with the same
            columns as the input returns.  The first row is ``null``: an
            unbiased standard deviation of a single observation is
            undefined, as in ``pandas.Series.ewm(...).std()``.

        """
        asset_cols = self._asset_cols()
        if is_halflife:
            exprs = [pl.col(c).ewm_std(half_life=window, min_samples=1).alias(c) for c in asset_cols]
        else:
            exprs = [pl.col(c).ewm_std(span=window, min_samples=1).alias(c) for c in asset_cols]
        return self._combined().with_columns(exprs)

    def exponential_cov(
        self, window: int = 30, is_halflife: bool = False, warmup: int = 0
    ) -> dict[Hashable, np.ndarray]:
        """Compute the exponentially weighted covariance matrix of returns.

        EWM covariance uses the identity
        ``Cov(X, Y) = EWM(X*Y) - EWM(X)*EWM(Y)`` applied to the
        *common non-null observations* of each pair, which is equivalent
        to ``pandas.DataFrame.ewm(span).cov(bias=True)``.

        Each date is included in the result as long as at least one
        matrix entry is non-NaN.  Cells involving a late-starting asset
        are ``NaN`` until that asset has enough observations; the date is
        never dropped on account of a single asset being unavailable.
        Dates where every cell is NaN (before the warmup period is met
        for any asset) are omitted.

        Args:
            window: Span (default) or half-life (when *is_halflife* is
                ``True``) of the exponential decay.  Defaults to ``30``.
            is_halflife: When ``True`` *window* is interpreted as the
                half-life; otherwise it is the EWMA span.  Defaults to
                ``False``.
            warmup: Minimum number of common observations required before
                a pair's cell is non-NaN.  Defaults to ``0`` (cells are
                non-NaN from the first shared observation).

        Returns:
            Dictionary keyed by index value (date or integer) mapping to
            a square symmetric ``numpy.ndarray`` of shape ``(n, n)``
            where ``n`` is the number of assets.  Row/column order
            matches ``data.assets``.  Unavailable cells are ``NaN``.

        """
        if isinstance(warmup, bool) or not isinstance(warmup, int):
            raise TypeError(f"warmup must be an integer, got {type(warmup).__name__}")  # noqa: TRY003
        if warmup < 0:
            raise ValueError(f"warmup must be a non-negative integer, got {warmup}")  # noqa: TRY003

        asset_cols = self._asset_cols()
        n = len(asset_cols)
        min_samples = 1 if warmup == 0 else warmup

        def _ewm(expr: pl.Expr) -> pl.Expr:
            """Apply EWM mean with the configured span or half-life."""
            if is_halflife:
                return expr.ewm_mean(half_life=window, min_samples=min_samples)
            return expr.ewm_mean(span=window, min_samples=min_samples)

        # For each pair restrict both series to their common non-null rows
        # so that all three EWMs use the same observation set.
        cov_exprs = [
            (
                _ewm(pl.col(a) * pl.col(b))
                - _ewm(pl.when(pl.col(b).is_null()).then(None).otherwise(pl.col(a)))
                * _ewm(pl.when(pl.col(a).is_null()).then(None).otherwise(pl.col(b)))
            ).alias(f"{a}_{b}")
            for i, a in enumerate(asset_cols)
            for b in asset_cols[i:]
        ]

        index_col = self._data.index.columns[0]
        pair_df = self._combined().with_columns(cov_exprs).drop(asset_cols)
        all_keys = pair_df[index_col].to_list()
        pair_arr = pair_df.drop(index_col).to_numpy()

        ii, jj = np.triu_indices(n)
        cube = np.full((len(all_keys), n, n), np.nan)
        cube[:, ii, jj] = pair_arr
        cube[:, jj, ii] = pair_arr

        # Drop dates where every cell is NaN (warmup not yet met for any asset)
        has_data = ~np.all(np.isnan(cube), axis=(1, 2))
        return {k: cube[t] for t, k in enumerate(all_keys) if has_data[t]}
