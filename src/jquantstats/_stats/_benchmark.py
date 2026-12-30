"""Benchmark-relative and factor metrics.

Split out of :mod:`jquantstats._stats._performance`, which had grown to 714 lines
across four unrelated concerns. This module owns the metrics that are only
meaningful *against a benchmark* — R-squared, information ratio, the CAPM Greeks
(alpha/beta) and the Treynor ratio — each of which raises
:class:`~jquantstats.exceptions.NoBenchmarkError` when none is configured.

The risk-adjusted-ratio family stays in ``_performance``; concentration metrics
live in ``_concentration``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import polars as pl

from .._periods import resolve_periods, returns_per_year
from ..exceptions import NoBenchmarkError
from ._core import columnwise_stat, series_mean, std_is_negligible
from ._internals import compounded_return, track_record

if TYPE_CHECKING:
    from ..data import Data


def _varies(values: np.ndarray) -> bool:
    """Return whether *values* differ by more than rounding noise.

    Args:
        values: Returns of the benchmark.

    Examples:
        >>> _varies(np.array([0.01, 0.02])), _varies(np.full(400, 0.001)), _varies(np.array([0.01]))
        (True, False, False)
    """
    return len(values) > 1 and not std_is_negligible(float(np.std(values, ddof=1)), float(np.mean(values)))


def _beta(strategy: np.ndarray, benchmark: np.ndarray) -> float:
    """Return the slope of *strategy* on *benchmark*, NaN if the benchmark is constant.

    Args:
        strategy: Returns of the strategy.
        benchmark: Returns of the benchmark on the same dates.

    Examples:
        >>> market = np.array([0.01, -0.02, 0.03])
        >>> round(_beta(2.0 * market, market), 10), _beta(market, np.full(3, 0.001))
        (2.0, nan)
    """
    if not _varies(benchmark):
        return float("nan")
    # 2x2 covariance matrix: [[var_strategy, cov], [cov, var_benchmark]]
    cov_matrix = np.cov(strategy, benchmark)
    return float(cov_matrix[0, 1] / cov_matrix[1, 1])


# ── Benchmark & factor mixin ─────────────────────────────────────────────────


class BenchmarkStatsMixin:
    """Mixin providing benchmark-relative and factor analytics.

    Covers R-squared, information ratio, the CAPM Greeks (alpha/beta) and the
    Treynor ratio. Every metric here requires ``self._data.benchmark`` and raises
    :class:`~jquantstats.exceptions.NoBenchmarkError` when it is absent — that
    shared precondition is what makes these a coherent unit.
    """

    _data: Data
    all: pl.DataFrame

    @columnwise_stat
    def r_squared(self, series: pl.Series, benchmark: str | None = None) -> float:
        """Measure the straight line fit of the equity curve.

        Args:
            series (pl.Series): The series to calculate R-squared for.
            benchmark (str, optional): The benchmark column name. Defaults to None.

        Returns:
            float: The R-squared value, ``float("nan")`` when either series is
                constant or there are fewer than two common observations.

        Raises:
            AttributeError: If no benchmark data is available.

        """
        if self._data.benchmark is None:
            raise NoBenchmarkError

        benchmark_col = benchmark or self._data.benchmark.columns[0]

        # Evaluate both series and benchmark as Series
        all_data = self.all
        dframe = all_data.select([series, pl.col(benchmark_col).alias("benchmark")]).drop_nulls()

        matrix = dframe.to_numpy()
        # Get actual Series

        strategy_np = matrix[:, 0]
        benchmark_np = matrix[:, 1]

        if not (_varies(strategy_np) and _varies(benchmark_np)):
            return float("nan")
        corr_matrix = np.corrcoef(strategy_np, benchmark_np)
        r = corr_matrix[0, 1]
        return float(r**2)

    @columnwise_stat
    def information_ratio(
        self,
        series: pl.Series,
        periods_per_year: int | float | None = None,
        benchmark: str | None = None,
        annualise: bool = False,
    ) -> float:
        """Calculate the information ratio.

        This is essentially the risk return ratio of the net profits.

        Args:
            series (pl.Series): The series to calculate information ratio for.
            periods_per_year (int, optional): Number of periods per year. Defaults to
                None, which infers the annualisation factor from the data.
            benchmark (str, optional): The benchmark column name. Defaults to None.
            annualise (bool, optional): Whether to annualise the ratio by multiplying by
                ``sqrt(periods_per_year)``. Defaults to ``False``, returning the raw
                information ratio, which matches the value returned by
                ``qs.stats.information_ratio``.  Set to ``True`` to annualise.

        Returns:
            float: The information ratio value. ``0.0`` when the returns equal
                the benchmark, as for the benchmark's own column.


        Returns NaN when:
            ``float("nan")`` when the returns differ from the benchmark by a
            constant, so that the standard deviation is numerically negligible,
            or when there are fewer than two observations.
        """
        if self._data.benchmark is None:
            raise NoBenchmarkError

        rows_per_year = self._data._periods_per_year
        ppy = resolve_periods(periods_per_year, returns_per_year(rows_per_year, series), "periods_per_year")

        benchmark_col = benchmark or self._data.benchmark.columns[0]
        all_series = self.all
        valid_pairs = pl.DataFrame({"strategy": series, "benchmark": all_series[benchmark_col]}).drop_nulls()
        active = valid_pairs["strategy"] - valid_pairs["benchmark"]

        mean_f = series_mean(active)
        std_val = cast(float | None, active.std())
        if std_is_negligible(std_val, mean_f):
            return 0.0 if mean_f == 0.0 else float("nan")

        ir = mean_f / cast(float, std_val)
        return float(ir * (ppy**0.5) if annualise else ir)

    @columnwise_stat
    def greeks(
        self, series: pl.Series, periods_per_year: int | float | None = None, benchmark: str | None = None
    ) -> dict[str, float]:
        """Calculate alpha and beta of the portfolio.

        Args:
            series (pl.Series): The series to calculate greeks for.
            periods_per_year (int, optional): Number of periods per year. Defaults to
                None, which infers the number from the data.
            benchmark (str, optional): The benchmark column name. Defaults to None.

        Returns:
            dict[str, float]: Dictionary containing alpha and beta values.


        Returns NaN when:
            Both alpha and beta are ``float("nan")`` when the benchmark is
            constant, or when there are fewer than two common observations.

        Raises:
            NoBenchmarkError: If the data has no benchmark.
        """
        if self._data.benchmark is None:
            raise NoBenchmarkError

        rows_per_year = self._data._periods_per_year
        ppy = resolve_periods(periods_per_year, returns_per_year(rows_per_year, series), "periods_per_year")

        benchmark_col = benchmark or self._data.benchmark.columns[0]

        # Evaluate both series and benchmark as Series
        all_data = self.all
        dframe = all_data.select([series, pl.col(benchmark_col).alias("benchmark")]).drop_nulls()
        matrix = dframe.to_numpy()

        # Get actual Series
        strategy_np = matrix[:, 0]
        benchmark_np = matrix[:, 1]

        beta = _beta(strategy_np, benchmark_np)
        if np.isnan(beta):
            return {"alpha": float("nan"), "beta": float("nan")}
        alpha = float(np.mean(strategy_np) - beta * np.mean(benchmark_np))

        return {"alpha": float(alpha * ppy), "beta": beta}

    @columnwise_stat
    def treynor_ratio(
        self,
        series: pl.Series,
        periods: int | float | None = None,
        benchmark: str | None = None,
    ) -> float:
        """Treynor ratio: annualised excess return divided by beta.

        Measures return per unit of systematic (market) risk. Unlike the Sharpe
        ratio, which divides by total volatility, the Treynor ratio divides by
        beta — making it most meaningful for well-diversified portfolios.

        QuantStats divides the *total* compounded return by beta instead, so
        its value grows with the length of the sample. The two agree only over
        exactly one year of data.

        Args:
            series (pl.Series): The returns series for one asset.
            periods (int | float, optional): Periods per year for CAGR
                annualisation. Defaults to the value inferred from the data.
            benchmark (str, optional): Benchmark column name. Defaults to the
                first benchmark column.

        Returns:
            float: Treynor ratio, or ``nan`` when beta is zero or the benchmark
                is unavailable.

        Raises:
            AttributeError: If no benchmark data is attached.

        Returns NaN when:
            ``float("nan")`` when the benchmark is constant, beta is zero, the
            series is empty, or the compounded NAV is non-positive.
        """
        if self._data.benchmark is None:
            raise NoBenchmarkError

        ppy = resolve_periods(periods, self._data._periods_per_year)

        benchmark_data = self._data.benchmark
        benchmark_col = benchmark or benchmark_data.columns[0]

        all_data = self.all
        dframe = all_data.select([series, pl.col(benchmark_col).alias("_bench")]).drop_nulls()
        matrix = dframe.to_numpy()
        strategy_np = matrix[:, 0]
        benchmark_np = matrix[:, 1]

        beta = _beta(strategy_np, benchmark_np)
        if np.isnan(beta) or beta == 0:
            return float("nan")

        n = len(track_record(series))
        nav_final = 1.0 + compounded_return(series)
        if nav_final <= 0:
            return float("nan")
        cagr = float(nav_final ** (ppy / n) - 1.0)
        return cagr / beta
