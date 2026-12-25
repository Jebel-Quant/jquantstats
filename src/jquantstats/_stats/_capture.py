"""Up- and down-market capture ratios.

Split out of `_reporting.py`: capture ratios are the only metrics in that
module that take an explicit benchmark series as an argument rather than
reading the benchmark off `Data`, and they share a computation that is worth
stating once.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from .._compounding import check_compoundable

if TYPE_CHECKING:
    from ..data import Data


class _CaptureStatsMixin:
    """Mixin providing up-market and down-market capture ratios."""

    _data: Data
    all: pl.DataFrame

    if TYPE_CHECKING:
        from .._protocol import DataLike

        data: DataLike

    @staticmethod
    def _geometric_mean(series: pl.Series) -> float:
        """Geometric mean return of *series*: ``prod(1 + r)^(1/n) - 1``.

        Args:
            series: A non-empty return series.

        Returns:
            The per-period geometric mean return.
        """
        check_compoundable(series)
        return float(float((series + 1.0).product()) ** (1.0 / len(series)) - 1.0)

    def _capture_ratio(self, benchmark: pl.Series, *, up: bool) -> dict[str, float]:
        """Ratio of each asset's geometric mean to the benchmark's, over up or down periods.

        Both means cover the same periods: those in which the asset has a
        return, too. Otherwise an asset with a shorter history would be
        compared with the benchmark at other times.

        Args:
            benchmark: Benchmark return series aligned row-by-row with the data.
            up: Use the periods with a positive benchmark return, else those
                with a negative one.

        Returns:
            dict[str, float]: Capture ratio per asset; ``float("nan")`` where
            there is no such period or the benchmark's mean is zero.
        """
        known = benchmark.cast(pl.Float64).fill_nan(None)
        selected = known > 0 if up else known < 0

        result: dict[str, float] = {}
        for col, series in self._data.items():
            common = selected & series.is_not_null()
            bench_geom = self._geometric_mean(known.filter(common)) if common.any() else 0.0
            result[col] = self._geometric_mean(series.filter(common)) / bench_geom if bench_geom else float("nan")
        return result

    def up_capture(self, benchmark: pl.Series) -> dict[str, float]:
        """Up-market capture ratio relative to an explicit benchmark series.

        Measures the fraction of the benchmark's upside that the strategy
        captures.  A value greater than 1.0 means the strategy outperformed
        the benchmark in rising markets.  Periods in which an asset has no
        return are left out for this asset and for the benchmark.

        Args:
            benchmark: Benchmark return series aligned row-by-row with the data.

        Returns:
            dict[str, float]: Up capture ratio per asset.

        Returns NaN when:
            Entries are ``float("nan")`` when the benchmark has no positive
            periods, its up-market geometric mean is zero, or an asset has no
            usable returns during those periods.
        """
        return self._capture_ratio(benchmark, up=True)

    def down_capture(self, benchmark: pl.Series) -> dict[str, float]:
        """Down-market capture ratio relative to an explicit benchmark series.

        A value less than 1.0 means the strategy lost less than the benchmark
        in falling markets (a desirable property).  Periods in which an asset
        has no return are left out for this asset and for the benchmark.

        Args:
            benchmark: Benchmark return series aligned row-by-row with the data.

        Returns:
            dict[str, float]: Down capture ratio per asset.

        Returns NaN when:
            Entries are ``float("nan")`` when the benchmark has no negative
            periods, its down-market geometric mean is zero, or an asset has no
            usable returns during those periods.
        """
        return self._capture_ratio(benchmark, up=False)
