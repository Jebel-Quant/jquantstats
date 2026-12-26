"""Rolling-window statistical metrics for financial returns data."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from .._compounding import check_compoundable
from .._periods import resolve_periods, returns_per_year
from .._windows import (
    in_full_window,
    require_window,
    rolling_alpha_beta,
    rolling_mean,
    rolling_std,
    undefined_if_constant,
)
from ..exceptions import NoBenchmarkError
from ._core import _to_float
from ._drawdown import _DrawdownMixin
from ._internals import _annualization_factor

if TYPE_CHECKING:
    from ..data import Data

# ── Rolling statistics mixin ─────────────────────────────────────────────────


class _RollingStatsMixin:
    """Mixin class providing rolling-window financial statistics methods.

    Separates rolling-window computations from the core point-in-time metrics
    in `_core`.  The concrete `Stats` class inherits from both.
    """

    _data: Data
    all: pl.DataFrame

    if TYPE_CHECKING:
        from .._protocol import DataLike

        data: DataLike

    def _scales(self, periods: int | float | None, name: str = "periods_per_year") -> dict[str, float]:
        """Return the square root of the number of returns per year of each asset.

        Args:
            periods: The number given by the caller, or None to infer it from
                the returns of each asset.
            name: Name of the parameter, for the error message.

        Returns:
            dict[str, float]: Asset name → annualisation factor of a ratio.

        Raises:
            ValueError: If *periods* is not positive and finite.

        """
        rows = self._data._periods_per_year
        return {
            col: _annualization_factor(resolve_periods(periods, returns_per_year(rows, series), name))
            for col, series in self._data.items()
        }

    def implied_volatility(
        self, periods: int | float | None = None, annualize: bool = True
    ) -> pl.DataFrame | dict[str, float]:
        """Calculate implied volatility using log returns.

        Uses log returns (ln(1 + r)) instead of simple returns for mathematical
        correctness with continuous compounding.

        When ``annualize=True`` (default), returns a rolling DataFrame of
        annualised log-return volatility: ``rolling_std(periods) * sqrt(periods)``.
        When ``annualize=False``, returns a scalar standard deviation per asset.

        Args:
            periods (int | float | None): Rolling window size and annualisation
                factor, a whole number.
                Defaults to one year of observations, inferred from the dates.
            annualize (bool): Whether to annualize and return a rolling series.
                Defaults to True.

        Returns:
            pl.DataFrame: Rolling annualised implied volatility (one column per
                asset) when ``annualize=True``.
            dict[str, float]: Scalar log-return std per asset when
                ``annualize=False``.

        Raises:
            ValueError: If *periods* is not positive, or not a whole number
                when ``annualize=True``.

        """
        ppy = resolve_periods(periods, self._data._periods_per_year)
        check_compoundable(self.all, self._data.assets)
        if annualize:
            window = max(2, round(ppy)) if periods is None else int(periods)
            if periods is not None and window != periods:
                raise ValueError(f"periods sets the window, so it must be whole, got {periods}")  # noqa: TRY003
            scale = self._scales(periods, "periods")
            return self.all.select(
                [pl.col(name) for name in self._data.date_col]
                + [
                    (rolling_std((1.0 + pl.col(col)).log(math.e), window) * scale[col]).alias(col)
                    for col, _ in self._data.items()
                ]
            )
        return {
            col: _to_float((1.0 + series.cast(pl.Float64)).log(math.e).cast(pl.Float64).std())
            for col, series in self._data.items()
        }

    @staticmethod
    def _pct_rank_series(s: pl.Series) -> float:
        """Percentile rank of the last price among all prices (pandas average method).

        Args:
            s (pl.Series): Window of price values, of which missing ones are left out.

        Returns:
            float: Rank of the last price in [0, 100].

        """
        arr = s.drop_nulls().to_numpy()
        current = arr[-1]
        n = len(arr)
        below = float(np.sum(arr < current))
        equal = float(np.sum(arr == current))
        return (below + (equal + 1) / 2) / n * 100.0

    def pct_rank(self, window: int = 60) -> pl.DataFrame:
        """Calculate the rolling percentile rank of prices within a window.

        Converts returns to a cumulative price series, then for each period
        returns the percentile rank (0-100) of the current price within the
        trailing ``window`` prices.  Matches ``qs.stats.pct_rank`` (pandas
        ``rank(pct=True)`` with ``method='average'``).

        Args:
            window (int): Rolling window size in rows, of which those without a
                return are left out. Defaults to 60.

        Returns:
            pl.DataFrame: Date column(s) plus one percentile-rank column per
                asset, null on rows without a return.

        Raises:
            ValueError: If window is not a positive integer.

        """
        require_window(window)

        cols: list[pl.Expr | pl.Series] = [pl.col(name) for name in self._data.date_col]
        for col, series in self._data.items():
            prices = _DrawdownMixin.prices(series)
            ranked = prices.rolling_map(
                function=self._pct_rank_series,
                window_size=window,
                min_samples=1,
            )
            full = in_full_window(pl.lit(ranked), pl.lit(prices), window)
            cols.append(pl.when(pl.lit(prices).is_not_null()).then(full).alias(col))

        return self.all.select(cols)

    def rolling_sortino(
        self,
        rolling_period: int = 126,
        periods_per_year: int | float | None = None,
    ) -> pl.DataFrame:
        """Calculate the rolling Sortino ratio.

        Args:
            rolling_period: Rolling window size. Defaults to 126.
            periods_per_year: Periods per year for annualisation.

        Returns:
            pl.DataFrame: Date column(s) plus one annualised rolling Sortino
            column per asset.

        Raises:
            ValueError: If rolling_period is not a positive integer.

        """
        require_window(rolling_period, "rolling_period")
        scale = self._scales(periods_per_year)
        exprs: list[pl.Expr] = []
        for col, _ in self._data.items():
            mean_ret = rolling_mean(pl.col(col), rolling_period)
            downside = rolling_mean(pl.col(col).clip(upper_bound=0.0) ** 2, rolling_period)
            exprs.append(((mean_ret / downside.sqrt()) * scale[col]).alias(col))
        return self.all.select([pl.col(name) for name in self._data.date_col] + exprs)

    def rolling_sharpe(
        self,
        rolling_period: int = 126,
        periods_per_year: int | float | None = None,
    ) -> pl.DataFrame:
        """Calculate the rolling Sharpe ratio.

        Args:
            rolling_period: Rolling window size. Defaults to 126.
            periods_per_year: Periods per year for annualisation.

        Returns:
            pl.DataFrame: Date column(s) plus one annualised rolling Sharpe
            column per asset, NaN for windows with constant returns.

        Raises:
            ValueError: If rolling_period is not a positive integer.

        """
        actual_window = rolling_period
        scale = self._scales(periods_per_year)
        require_window(actual_window, "rolling_period")
        return self.all.select(
            [pl.col(name) for name in self._data.date_col]
            + [
                undefined_if_constant(
                    rolling_mean(pl.col(col), actual_window) / rolling_std(pl.col(col), actual_window) * scale[col],
                    pl.col(col),
                    actual_window,
                ).alias(col)
                for col, _ in self._data.items()
            ]
        )

    def rolling_greeks(
        self,
        rolling_period: int = 126,
        periods_per_year: int | float | None = None,
        benchmark: str | None = None,
    ) -> pl.DataFrame:
        """Rolling alpha and beta versus the benchmark.

        Computes rolling alpha (annualised) and beta for each asset against the
        benchmark using a trailing window.  Beta is estimated via the standard
        OLS formula: ``cov(asset, bench) / var(bench)``.  Alpha is the
        per-period intercept annualised by multiplying by *periods_per_year*.
        Only rows on which both the asset and the benchmark have a return are used.

        Args:
            rolling_period (int): Trailing window size. Defaults to 126.
            periods_per_year (int | float, optional): Periods per year used to
                annualise alpha. Defaults to the value inferred from the data.
            benchmark (str, optional): Benchmark column name. Defaults to the
                first benchmark column.

        Returns:
            pl.DataFrame: Date column(s) followed by ``{asset}_alpha`` and
                ``{asset}_beta`` columns for every asset, NaN for windows
                with a constant benchmark.

        Raises:
            AttributeError: If no benchmark data is attached.
            ValueError: If *rolling_period* is not a positive integer.
        """
        if self._data.benchmark is None:
            raise NoBenchmarkError
        require_window(rolling_period, "rolling_period")

        all_df = self.all
        bench_col = benchmark or self._data.benchmark.columns[0]

        exprs: list[pl.Expr] = []
        for col, series in self._data.items():
            annual = returns_per_year(self._data._periods_per_year, series)
            ppy = resolve_periods(periods_per_year, annual, "periods_per_year")
            alpha, beta = rolling_alpha_beta(col, bench_col, rolling_period)
            exprs.extend([beta.alias(f"{col}_beta"), (alpha * ppy).alias(f"{col}_alpha")])

        return all_df.select([pl.col(name) for name in self._data.date_col] + exprs)

    def rolling_volatility(
        self,
        rolling_period: int = 126,
        periods_per_year: int | float | None = None,
        annualize: bool = True,
    ) -> pl.DataFrame:
        """Calculate the rolling volatility of returns.

        Args:
            rolling_period: Rolling window size. Defaults to 126.
            periods_per_year: Periods per year for annualisation.
            annualize: Multiply by ``sqrt(periods_per_year)`` when True (default).

        Returns:
            pl.DataFrame: Date column(s) plus one rolling volatility column
            per asset.

        Raises:
            ValueError: If rolling_period is not a positive integer.
            TypeError: If periods_per_year is not numeric.

        """
        actual_window = rolling_period
        scale = self._scales(periods_per_year)
        require_window(actual_window, "rolling_period")
        return self.all.select(
            [pl.col(name) for name in self._data.date_col]
            + [
                (rolling_std(pl.col(col), actual_window) * (scale[col] if annualize else 1.0)).alias(col)
                for col, _ in self._data.items()
            ]
        )
