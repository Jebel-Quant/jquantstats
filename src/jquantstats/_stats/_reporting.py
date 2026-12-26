"""Temporal reporting metrics.

Capture ratios live in `_capture.py` and the aggregating `summary` /
`annual_breakdown` pair in `_summary.py`; all three are composed into `Stats`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from .._compounding import check_compoundable
from .._periods import frequency_interval, require_dates, resolve_periods, returns_per_year
from ._core import _drawdown_series, _to_float, columnwise_stat
from ._internals import _comp_return, _track_record

if TYPE_CHECKING:
    from ..data import Data

# ── Reporting statistics mixin ───────────────────────────────────────────────


class _ReportingStatsMixin:
    """Mixin providing temporal reporting metrics.

    Covers: periods per year, average drawdown, CAGR, expected return, RAR,
    Calmar ratio, recovery factor, max drawdown duration, and monthly win rate.

    Cross-mixin dependencies:
        - _BasicStatsMixin: exposure
        - _DrawdownMixin: drawdown_details
    """

    _data: Data
    all: pl.DataFrame

    if TYPE_CHECKING:
        from .._protocol import DataLike

        data: DataLike

        def exposure(self) -> dict[str, float]:
            """Defined on _BasicStatsMixin."""

        def drawdown_details(self) -> dict[str, pl.DataFrame]:
            """Defined on _DrawdownMixin."""

    @property
    def periods_per_year(self) -> float:
        """Estimate the number of rows per year from the data index spacing.

        Rows without a return count as well. Metrics that scale a mean or a
        standard deviation, such as `sharpe`, use the number of returns per
        year of each asset instead.

        Returns:
            float: Estimated number of rows per calendar year.
        """
        return self._data._periods_per_year

    @columnwise_stat
    def avg_drawdown(self, series: pl.Series) -> float:
        """Average drawdown across all underwater periods.

        Returns 0.0 when there are no underwater periods.

        Matches the QuantStats sign convention: drawdown is expressed as a
        negative fraction (e.g. ``-0.2`` for 20% below peak). The value itself
        differs from "Avg. Drawdown" in the QuantStats report, which averages
        the deepest point of each drawdown episode.

        Args:
            series (pl.Series): Series of additive daily returns.

        Returns:
            float: Mean drawdown in [-1, 0].
        """
        dd = _drawdown_series(series)
        in_dd = dd.filter(dd > 0)
        # A series that never falls below its high-water mark has an average drawdown of exactly 0.0.
        if in_dd.is_empty():
            return 0.0
        return -_to_float(in_dd.mean())

    @columnwise_stat
    def cagr(
        self,
        series: pl.Series,
        rf: float = 0.0,
        compounded: bool = True,
        periods: int | float | None = None,
    ) -> float:
        """Calculate the Compound Annual Growth Rate (CAGR) of excess returns.

        CAGR represents the geometric mean annual growth rate, providing a
        smoothed annualized return that accounts for compounding effects.

        The time runs from the first to the last return of the asset. Empty
        returns in between count as time without a gain or loss.

        Args:
            series (pl.Series): Series of additive daily returns.
            rf (float): Annualized risk-free rate, spread over the returns of a
                year. Defaults to 0.0.
            compounded (bool): Whether to compound returns. Defaults to True.
                Returns that are added up and lose more than 100% give NaN.
            periods: Periods per year for annualisation. Defaults to ``periods_per_year``.

        Returns:
            float: CAGR of excess returns.

        Returns NaN when:
            ``float("nan")`` when the series has no returns.
        """
        raw_periods = resolve_periods(periods, self._data._periods_per_year)
        series = _track_record(series)
        n = len(series)
        if n == 0:
            return float("nan")
        # Empty rows take no part of the rate, so the returns that exist share all of it.
        excess = series.cast(pl.Float64) - rf / returns_per_year(raw_periods, series)
        if compounded:
            check_compoundable(series)
            # A total loss stays a total loss after the risk-free rate.
            total = _comp_return(excess.clip(lower_bound=-1.0))
        else:
            total = _to_float(excess.sum())
        years = n / raw_periods
        if total < -1.0:
            return float("nan")  # added-up losses above 100% have no growth rate
        return float((1.0 + total) ** (1.0 / years) - 1.0)

    def expected_return(
        self,
        aggregate: str | None = None,
        compounded: bool = True,
    ) -> dict[str, float]:
        """Expected return with optional period aggregation.

        Returns the arithmetic mean of per-period returns.  When *aggregate* is
        provided the returns are first compounded (or summed) within each
        calendar period, and the mean is taken over those period returns.

        Args:
            aggregate (str | None): Period to aggregate to before computing the
                mean: ``'weekly'``, ``'monthly'``, ``'quarterly'``,
                ``'yearly'`` / ``'annual'``, or the same as ``'W'``, ``'ME'``,
                ``'QE'``, ``'YE'`` or ``'1w'``, ``'1mo'``, ``'3mo'``, ``'1y'``.
                Defaults to ``None`` (raw per-period mean).
            compounded (bool): Compound returns within each period when
                *aggregate* is set. Defaults to ``True``.

        Returns:
            dict[str, float]: Mean return per asset for the specified period.

        Raises:
            ValueError: If *aggregate* is an unrecognised string.
            DatesRequiredError: If *aggregate* is given and the data has no
                dates.

        Returns NaN when:
            Entries are ``float("nan")`` when an asset has no non-null
            observations.
        """

        def _geomean(s: pl.Series) -> float:
            """Per-period geometric mean: (product(1 + r))^(1/n) - 1."""
            n = s.count()
            if n == 0:
                return float("nan")
            check_compoundable(s)
            return float(_to_float((1.0 + s.cast(pl.Float64)).product()) ** (1.0 / n) - 1.0)

        def _raw_expected_returns() -> dict[str, float]:
            """Return the geometric mean of each raw return series."""
            return {col: _geomean(series.drop_nulls()) for col, series in self._data.items()}

        if aggregate is None:
            return _raw_expected_returns()

        interval = frequency_interval(aggregate)

        all_df = self.all
        date_col_name = self._data.date_col[0]
        require_dates(all_df[date_col_name], "expected_return with an aggregate")

        agg_expr = ((1.0 + pl.col("ret")).product() - 1.0) if compounded else pl.col("ret").sum()

        result: dict[str, float] = {}
        for col, series in self._data.items():
            if compounded:
                check_compoundable(series)
            df = (
                pl.DataFrame({"date": all_df[date_col_name], "ret": series})
                .drop_nulls()
                .with_columns(pl.col("date").dt.truncate(interval).alias("period"))
            )
            period_rets = df.group_by("period").agg(agg_expr.alias("ret"))["ret"]
            result[col] = _geomean(period_rets.alias(col))
        return result

    def rar(self, periods: int | float | None = None) -> dict[str, float]:
        """Risk-Adjusted Return: CAGR divided by exposure.

        Measures annualised return per unit of market participation time,
        matching the quantstats convention.

        Args:
            periods: Periods per year for CAGR annualisation. Defaults to ``periods_per_year``.

        Returns:
            dict[str, float]: RAR per asset, ``float("nan")`` for an asset
                without any nonzero return, whose exposure is zero.
        """
        cagr = self.cagr(periods=periods)
        exp = self.exposure()
        return {col: cagr[col] / exp[col] if exp[col] else float("nan") for col in cagr}

    @columnwise_stat
    def calmar(self, series: pl.Series, periods: int | float | None = None) -> float:
        """Calmar ratio (CAGR divided by maximum drawdown).

        Returns ``nan`` when the maximum drawdown is zero.

        Args:
            series (pl.Series): Series of additive daily returns.
            periods: Annualisation factor. Defaults to ``periods_per_year``.

        Returns:
            float: Calmar ratio, or ``nan`` if max drawdown is zero.
        """
        raw_periods = float(resolve_periods(periods, self._data._periods_per_year))
        max_dd = _to_float(_drawdown_series(series).max())
        if max_dd <= 0:
            return float("nan")
        n = len(_track_record(series))
        comp_return = _comp_return(series)
        cagr = float((1.0 + comp_return) ** (raw_periods / n)) - 1.0
        return cagr / max_dd

    @columnwise_stat
    def recovery_factor(self, series: pl.Series) -> float:
        """Recovery factor (total return divided by maximum drawdown).

        As in QuantStats, the total return is the simple sum of returns, not
        compounded.  Unlike QuantStats, which takes the absolute value, the
        factor is negative for a strategy that lost money.  Returns ``nan``
        when the maximum drawdown is zero.

        Args:
            series (pl.Series): Series of additive daily returns.

        Returns:
            float: Recovery factor, or ``nan`` if max drawdown is zero.
        """
        max_dd = _to_float(_drawdown_series(series).max())
        if max_dd <= 0:
            return float("nan")
        total_return = _to_float(series.sum())
        return total_return / max_dd

    def max_drawdown_duration(self) -> dict[str, float | int | None]:
        """Duration of the longest drawdown per asset, in calendar days (or periods).

        This is the largest ``duration`` in `drawdown_details`: the days from
        the first day below the peak to the recovery, or to the last day of the
        drawdown inclusive if it has not recovered.  For integer-indexed data
        each row counts as one period.

        Returns:
            dict[str, float | int | None]: Asset → max drawdown duration.
            Returns 0 when there are no underwater periods.

        """
        details = self.drawdown_details()
        return {col: int(_to_float(periods["duration"].max())) for col, periods in details.items()}

    def monthly_win_rate(self) -> dict[str, float]:
        """Fraction of calendar months with a positive compounded return per asset.

        Requires a temporal (Date / Datetime) index.  Returns ``nan`` per
        asset when no temporal index is present.

        Returns:
            dict[str, float]: Monthly win rate in [0, 1] per asset.

        Returns NaN when:
            Entries are ``float("nan")`` when no temporal index is present or an
            asset has no non-null observations.
        """
        all_df = self.all
        date_col_name = self._data.date_col[0] if self._data.date_col else None
        if date_col_name is None or not all_df[date_col_name].dtype.is_temporal():
            return {col: float("nan") for col, _ in self._data.items()}

        result: dict[str, float] = {}
        for col, series in self._data.items():
            check_compoundable(series)
            df = (
                all_df.select([date_col_name, col])
                .drop_nulls()
                .with_columns(
                    [
                        pl.col(date_col_name).dt.year().alias("_year"),
                        pl.col(date_col_name).dt.month().alias("_month"),
                    ]
                )
            )
            monthly = (
                df.group_by(["_year", "_month"])
                .agg((pl.col(col) + 1.0).product().alias("gross"))
                .with_columns((pl.col("gross") - 1.0).alias("monthly_return"))
            )
            n_total = len(monthly)
            if n_total == 0:
                result[col] = float("nan")
            else:
                n_positive = int((monthly["monthly_return"] > 0).sum())
                result[col] = n_positive / n_total
        return result
