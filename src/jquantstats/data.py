"""Financial returns data container and manipulation utilities."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterator
from datetime import timedelta
from typing import Literal, cast

import polars as pl

from ._data_reshape import _ReshapeMixin
from ._plots import DataPlots
from ._price_gaps import _fill_short_gaps, _validate_max_gap
from ._reports import Reports
from ._stats import Stats
from ._types import NativeFrame, NativeFrameOrScalar
from ._utils import DataUtils
from ._utils._construction import (
    DATE_COLUMN,
    _align_returns_benchmark,
    _apply_null_strategy,
    _canonicalise_date_column,
    _handle_missing_prices,
    _match_dates,
    _nan_to_null,
    _parse_date_column,
    _prices_to_returns,
    _reject_duplicate_dates,
    _reject_non_numeric_columns,
    _reject_unusable_prices,
    _subtract_risk_free,
    _to_polars,
    _value_columns,
)
from ._utils._construction import (
    interpolate as interpolate,  # re-exported for `from jquantstats import interpolate`
)


@dataclasses.dataclass(frozen=True, slots=True)
class Data(_ReshapeMixin):
    """A container for financial returns data and an optional benchmark.

    Provides methods for analyzing and manipulating financial returns data,
    including resampling, truncation, and access to statistical metrics and
    visualizations via the ``stats`` and ``plots`` properties.

    Attributes:
        returns (pl.DataFrame): DataFrame containing returns data with assets
            as columns.
        benchmark (pl.DataFrame | None): Optional benchmark returns DataFrame.
            Defaults to None.
        index (pl.DataFrame): DataFrame containing the date index for the
            returns data. A temporal index column is always named ``'date'``
            — see *Date column* below.

    Date column:
        Whatever the input frames called it, a temporal index column ends up
        as ``'date'``, the same name the `Portfolio` internals use. So
        ``data.index['date']`` works on every `Data` object, however it was
        built, and ``Data.date_col`` stays the safest way to read the name —
        a date-free (integer-indexed) object keeps its own index column name.

    """

    returns: pl.DataFrame
    index: pl.DataFrame
    benchmark: pl.DataFrame | None = None

    def __post_init__(self) -> None:
        """Normalise the index column name and missing values, and validate the Data object."""
        object.__setattr__(self, "returns", _nan_to_null(self.returns))
        if self.benchmark is not None:
            object.__setattr__(self, "benchmark", _nan_to_null(self.benchmark))
        self._canonicalise_index()
        self._validate_index()
        self._validate_row_counts()

    def _canonicalise_index(self) -> None:
        """Parse a text index into dates and rename the first temporal column to ``'date'``.

        Canonicalise here rather than in the constructors alone, so a Data built
        by hand (or rebuilt by a reshape) carries the same index column name.
        """
        if self.index.width:
            object.__setattr__(self, "index", _parse_date_column(self.index, "index", self.index.columns[0]))
        temporal = [name for name, dtype in self.index.schema.items() if dtype.is_temporal()]
        if temporal and temporal[0] != DATE_COLUMN:
            object.__setattr__(self, "index", self.index.rename({temporal[0]: DATE_COLUMN}))

    def _validate_index(self) -> None:
        """Require at least two timestamps in monotonically increasing order.

        Raises:
            ValueError: If the index has fewer than two rows or is not sorted.
        """
        # You need at least two points
        if self.index.shape[0] < 2:
            raise ValueError("Index must contain at least two timestamps.")  # noqa: TRY003

        # Check index is monotonically increasing
        datetime_col = self.index[self.index.columns[0]]
        if not datetime_col.is_sorted():
            raise ValueError("Index must be monotonically increasing.")  # noqa: TRY003

    def _validate_row_counts(self) -> None:
        """Require returns (and benchmark, if any) to have one row per index entry.

        Raises:
            ValueError: If returns or benchmark row counts differ from the index.
        """
        # Check row count matches returns
        if self.returns.shape[0] != self.index.shape[0]:
            raise ValueError("Returns and index must have the same number of rows.")  # noqa: TRY003

        # Check row count matches benchmark (if provided)
        if self.benchmark is not None and self.benchmark.shape[0] != self.index.shape[0]:
            raise ValueError("Benchmark and index must have the same number of rows.")  # noqa: TRY003

    @classmethod
    def from_returns(
        cls,
        returns: NativeFrame,
        rf: NativeFrameOrScalar = 0.0,
        benchmark: NativeFrame | None = None,
        date_col: str | None = None,
        null_strategy: Literal["raise", "drop", "forward_fill"] | None = None,
    ) -> Data:
        """Create a Data object from returns and optional benchmark.

        Args:
            returns (NativeFrame): Financial returns data. First column should
                be the date column, remaining columns are asset returns.
            rf (float | NativeFrame): Risk-free rate. Defaults to 0.0 (no
                risk-free rate adjustment).

                - If float: Constant risk-free rate applied to all dates.
                - If NativeFrame: Time-varying risk-free rate with a rate for
                  every date of the returns. More dates are fine.

            benchmark (NativeFrame | None): Benchmark returns. Defaults to
                None (no benchmark). First column should be the date column,
                remaining columns are benchmark returns. Returns and
                benchmark are aligned on their common dates; if either frame
                contains dates the other lacks, those rows are dropped and a
                `BenchmarkAlignmentWarning` is emitted. Dates and datetimes
                can be mixed: a date equals midnight of that day, and the
                result has the date type of the returns.
            date_col (str | None): Name of the date column in the DataFrames.
                Defaults to ``None``, which auto-detects the first temporal
                column of each frame. Pass a name to nominate a column
                explicitly — required for dates stored as text and for an
                integer row index, which auto-detection will not find.
                Year-first text (``2023-12-31``) is parsed; other text and
                whole numbers that look like dates (``20231231``) raise
                `InvalidDateColumnError`. A date column is renamed to
                ``'date'`` on the resulting object.
            null_strategy ({"raise", "drop", "forward_fill"} | None): How to
                handle missing values, null or NaN, in *returns* and
                *benchmark*. Defaults to ``None``.

                - ``None`` — no null checking; missing values stay in the
                  data as null, and the statistics skip them.
                - ``"raise"`` — raise `NullsInReturnsError` if any null is
                  found.
                - ``"drop"`` — silently drop every row that contains at least
                  one null.
                - ``"forward_fill"`` — fill each null with the most recent
                  non-null value in the same column.

                Note: NaN counts as missing and is turned into null, with
                every strategy.

        Returns:
            Data: Object containing excess returns and benchmark (if any),
            with methods for analysis and visualization through the ``stats``
            and ``plots`` properties.

        Raises:
            ValueError: If *rf* is NaN or infinite.
            MissingDateColumnError: If *date_col* is not a column of
                *returns*, *benchmark*, or a DataFrame-valued *rf* — or, when
                *date_col* is ``None``, if one of those frames has no temporal
                column to auto-detect. Raised before any joins so the
                offending frame is named explicitly.
            NullsInReturnsError: If *null_strategy* is ``"raise"`` and the
                data contains null values.
            NonNumericColumnError: If a column other than the dates is not
                numeric.
            MissingRiskFreeRateError: If a frame-valued *rf* has no rate for a
                date of the returns.
            TimeZoneMismatchError: If only some of the frames have datetimes
                with a time zone.
            ValueError: If there are no overlapping dates between returns and
                benchmark.

        Warns:
            BenchmarkAlignmentWarning: If aligning returns and benchmark on
                their common dates drops rows from either frame.

        Examples:
            Basic usage. Note the ``Date`` column is canonicalised to ``date``:

            >>> import polars as pl
            >>> from jquantstats import Data
            >>> returns = pl.DataFrame(
            ...     {"Date": ["2023-01-01", "2023-01-02", "2023-01-03"], "Asset1": [0.01, -0.02, 0.03]}
            ... ).with_columns(pl.col("Date").str.to_date())
            >>> data = Data.from_returns(returns=returns)
            >>> data.assets
            ['Asset1']
            >>> data.all.columns
            ['date', 'Asset1']

            With benchmark and risk-free rate:

            >>> benchmark = pl.DataFrame(
            ...     {"Date": ["2023-01-01", "2023-01-02", "2023-01-03"], "Market": [0.005, -0.01, 0.02]}
            ... ).with_columns(pl.col("Date").str.to_date())
            >>> data = Data.from_returns(returns=returns, benchmark=benchmark, rf=0.0002)
            >>> data.benchmark.columns
            ['Market']

            Handling nulls automatically. ``"drop"`` mirrors pandas/'uantStats
            behaviour and loses the offending row; ``"forward_fill"`` keeps it:

            >>> returns_with_nulls = pl.DataFrame(
            ...     {"Date": ["2023-01-01", "2023-01-02", "2023-01-03"], "Asset1": [0.01, None, 0.03]}
            ... ).with_columns(pl.col("Date").str.to_date())
            >>> Data.from_returns(returns=returns_with_nulls, null_strategy="drop").returns["Asset1"].to_list()
            [0.01, 0.03]
            >>> Data.from_returns(
            ...     returns=returns_with_nulls, null_strategy="forward_fill"
            ... ).returns["Asset1"].to_list()
            [0.01, 0.01, 0.03]

        """
        if isinstance(rf, int | float) and not math.isfinite(rf):
            raise ValueError(f"rf must be finite, got {rf}")  # noqa: TRY003

        # Resolve the date column once, up front: a temporal axis is renamed to the
        # canonical 'date' on every frame, so the joins below — and the resulting
        # object — speak one column name whatever the caller's frames were labelled.
        # A frame-valued rf carries the same date_col, so it resolves the same way.
        returns_pl, resolved_col = _canonicalise_date_column(_to_polars(returns), "returns", date_col)
        benchmark_pl = (
            _canonicalise_date_column(_to_polars(benchmark), "benchmark", date_col)[0]
            if benchmark is not None
            else None
        )
        # accept ints (e.g. rf=0) by coercing to float
        rf_converted: float | pl.DataFrame = (
            float(rf) if isinstance(rf, int | float) else _canonicalise_date_column(_to_polars(rf), "rf", date_col)[0]
        )

        _reject_non_numeric_columns(returns_pl, "returns", resolved_col)
        if benchmark_pl is not None:
            _reject_non_numeric_columns(benchmark_pl, "benchmark", resolved_col)
        if isinstance(rf_converted, pl.DataFrame):
            _reject_non_numeric_columns(rf_converted, "rf", resolved_col)

        returns_pl = _apply_null_strategy(returns_pl, resolved_col, "returns", null_strategy)
        _reject_duplicate_dates(returns_pl, "returns", resolved_col)
        date_type = returns_pl.schema[resolved_col]
        if isinstance(rf_converted, pl.DataFrame):
            _reject_duplicate_dates(rf_converted, "rf", resolved_col)
            rf_converted = rf_converted.with_columns(
                _match_dates(rf_converted[resolved_col], date_type, "rf", "returns")
            )
        if benchmark_pl is not None:
            benchmark_pl = _apply_null_strategy(benchmark_pl, resolved_col, "benchmark", null_strategy)
            _reject_duplicate_dates(benchmark_pl, "benchmark", resolved_col)
            benchmark_pl = benchmark_pl.with_columns(
                _match_dates(benchmark_pl[resolved_col], date_type, "benchmark", "returns")
            )
            returns_pl, benchmark_pl = _align_returns_benchmark(returns_pl, benchmark_pl, resolved_col)

        index = returns_pl.select(resolved_col)
        excess_returns = _subtract_risk_free(returns_pl, rf_converted, resolved_col).drop(resolved_col)
        excess_benchmark = (
            _subtract_risk_free(benchmark_pl, rf_converted, resolved_col).drop(resolved_col)
            if benchmark_pl is not None
            else None
        )

        return cls(returns=excess_returns, benchmark=excess_benchmark, index=index)

    @classmethod
    def from_prices(
        cls,
        prices: NativeFrame,
        rf: NativeFrameOrScalar = 0.0,
        benchmark: NativeFrame | None = None,
        date_col: str | None = None,
        null_strategy: Literal["raise", "drop"] | None = None,
        max_gap: int = 0,
    ) -> Data:
        """Create a Data object from prices and optional benchmark.

        Converts price levels to returns via percentage change and delegates
        to `from_returns`. The first row of each asset is dropped because no
        prior price is available to compute a return.

        Args:
            prices (NativeFrame): Price-level data. First column should be
                the date column; remaining columns are asset prices.
            rf (float | NativeFrame): Risk-free rate. Forwarded to
                `from_returns`; a frame-valued *rf* has its date column
                canonicalised on the way, exactly as *prices* does. Defaults
                to 0.0 (no risk-free rate adjustment).
            benchmark (NativeFrame | None): Benchmark prices. Converted to
                returns in the same way as ``prices`` before being forwarded
                to `from_returns`. Defaults to None (no benchmark).
            date_col (str | None): Name of the date column in the DataFrames.
                Defaults to ``None``, which auto-detects the first temporal
                column of each frame. Forwarded unchanged to `from_returns`;
                whichever column is used is renamed to ``'date'`` on the
                resulting object.
            null_strategy ({"raise", "drop"} | None): How to
                handle missing prices, null or NaN. It is applied to the prices,
                before they become returns. Gaps that *max_gap* fills
                no longer count as missing. Defaults to ``None``.

                - ``None`` — no null checking. A missing price gives two null
                  returns, and the price move across the gap is lost.
                - ``"raise"`` — raise `NullsInReturnsError` if any price is
                  missing.
                - ``"drop"`` — drop every date on which a price is missing,
                  for an asset or the benchmark. The next return covers the
                  whole gap.
            max_gap (int): The longest gap to fill, as the number of
                consecutive missing prices of an asset or the benchmark. The
                last price is carried forward, so the return is zero in the
                gap, and the move is booked when the price returns. A longer
                gap is not filled at all, nor are missing prices before the
                first or after the last one. Null and NaN both count as
                missing. Defaults to 0, which fills nothing.

        Returns:
            Data: Object containing excess returns derived from the supplied
            prices, with methods for analysis and visualization through the
            ``stats`` and ``plots`` properties.

        Raises:
            MissingDateColumnError: If *date_col* is not a column of *prices*
                or *benchmark* — or, when *date_col* is ``None``, if either
                frame has no temporal column to auto-detect. Raised before
                returns are derived so the offending frame is named explicitly.
            TypeError: If *max_gap* is not an integer.
            ValueError: If *null_strategy* is not one of these values, if
                *max_gap* is negative, or if *rf* is NaN or infinite.
            UnusablePriceError: If a price is zero or infinite.
            NullsInReturnsError: If *null_strategy* is ``"raise"`` and a price
                is missing.
            NonNumericColumnError: If a column other than the dates is not
                numeric.
            MissingRiskFreeRateError: If a frame-valued *rf* has no rate for a
                date of the returns.
            TimeZoneMismatchError: If only some of the frames have datetimes
                with a time zone.

        Examples:
            Prices become returns, so the first row is consumed:

            >>> import polars as pl
            >>> from jquantstats import Data
            >>> prices = pl.DataFrame(
            ...     {"Date": ["2023-01-01", "2023-01-02", "2023-01-03"], "Asset1": [100.0, 101.0, 99.0]}
            ... ).with_columns(pl.col("Date").str.to_date())
            >>> data = Data.from_prices(prices=prices)
            >>> data.returns.height
            2
            >>> [round(r, 6) for r in data.returns["Asset1"].to_list()]
            [0.01, -0.019802]

            If a date without a price is dropped, the move across the gap is kept, here from 100 to 99:

            >>> gap = pl.DataFrame({"Date": pl.date_range(pl.date(2023, 1, 1), pl.date(2023, 1, 4), eager=True)})
            >>> gap = gap.with_columns(Asset1=pl.Series([100.0, None, 99.0, 99.0]))
            >>> [round(r, 6) for r in Data.from_prices(gap, null_strategy="drop").returns["Asset1"].to_list()]
            [-0.01, 0.0]

            With ``max_gap`` the last price is carried over a short gap instead:

            >>> [round(r, 6) for r in Data.from_prices(gap, max_gap=1).returns["Asset1"].to_list()]
            [0.0, -0.01, 0.0]

        """
        _validate_max_gap(max_gap)
        prices_pl, resolved_col = _canonicalise_date_column(_to_polars(prices), "prices", date_col)
        _reject_non_numeric_columns(prices_pl, "prices", resolved_col)
        _reject_unusable_prices(prices_pl, "prices", resolved_col)
        if max_gap:
            prices_pl = _fill_short_gaps(prices_pl, _value_columns(prices_pl, resolved_col), max_gap)
        benchmark_pl: pl.DataFrame | None = None
        if benchmark is not None:
            benchmark_pl, benchmark_col = _canonicalise_date_column(_to_polars(benchmark), "benchmark", date_col)
            _reject_non_numeric_columns(benchmark_pl, "benchmark", benchmark_col)
            _reject_unusable_prices(benchmark_pl, "benchmark", benchmark_col)
            if max_gap:
                benchmark_pl = _fill_short_gaps(benchmark_pl, _value_columns(benchmark_pl, benchmark_col), max_gap)

        prices_pl, benchmark_pl = _handle_missing_prices(prices_pl, benchmark_pl, resolved_col, null_strategy)
        returns_pl = _prices_to_returns(prices_pl, resolved_col)
        benchmark_returns = None if benchmark_pl is None else _prices_to_returns(benchmark_pl, resolved_col)

        # A frame-valued rf is canonicalised here too, since the frames handed on
        # below are resolved already and date_col no longer describes them.
        rf_forwarded: NativeFrameOrScalar = (
            rf if isinstance(rf, int | float) else _canonicalise_date_column(_to_polars(rf), "rf", date_col)[0]
        )

        # Naming the resolved column keeps auto-detection from picking a different
        # one downstream — it would not find a non-temporal (e.g. integer) index.
        return cls.from_returns(
            returns=returns_pl,
            rf=rf_forwarded,
            benchmark=benchmark_returns,
            date_col=resolved_col,
        )

    def __repr__(self) -> str:
        """Return a string representation of the Data object."""
        rows = len(self.index)
        date_cols = self.date_col
        if date_cols:
            date_column = date_cols[0]
            start = self.index[date_column].min()
            end = self.index[date_column].max()
            return f"Data(assets={self.assets}, rows={rows}, start={start!s}, end={end!s})"
        return f"Data(assets={self.assets}, rows={rows})"  # pragma: no cover  # __post_init__ requires ≥1 index column

    @property
    def plots(self) -> DataPlots:
        """Provides access to visualization methods for the financial data.

        Returns:
            DataPlots: An instance of the DataPlots class initialized with this data.

        """
        return DataPlots(self)

    @property
    def stats(self) -> Stats:
        """Provides access to statistical analysis methods for the financial data.

        Returns:
            Stats: An instance of the Stats class initialized with this data.

        """
        return Stats(self)

    @property
    def reports(self) -> Reports:
        """Provides access to reporting methods for the financial data.

        Returns:
            Reports: An instance of the Reports class initialized with this data.

        """
        return Reports(self)

    @property
    def utils(self) -> DataUtils:
        """Provides access to utility transforms and conversions for the financial data.

        Returns:
            DataUtils: An instance of the DataUtils class initialized with this data.

        """
        return DataUtils(self)

    @property
    def date_col(self) -> list[str]:
        """Return the column names of the index DataFrame.

        Returns:
            list[str]: List of column names in the index DataFrame, typically containing
                      the date column name.

        """
        return list(self.index.columns)

    @property
    def assets(self) -> list[str]:
        """Return the combined list of asset column names from returns and benchmark.

        Returns:
            list[str]: List of all asset column names from both returns and benchmark
                      (if available).

        """
        if self.benchmark is not None:
            return list(self.returns.columns) + list(self.benchmark.columns)
        return list(self.returns.columns)

    @property
    def all(self) -> pl.DataFrame:
        """Combine index, returns, and benchmark data into a single DataFrame.

        This property provides a convenient way to access all data in a single DataFrame,
        which is useful for analysis and visualization.

        Returns:
            pl.DataFrame: A DataFrame containing the index, all returns data, and benchmark data
                         (if available) combined horizontally.

        """
        if self.benchmark is None:
            return pl.concat([self.index, self.returns], how="horizontal_extend")
        else:
            return pl.concat([self.index, self.returns, self.benchmark], how="horizontal_extend")

    def describe(self) -> pl.DataFrame:
        """Return a tidy summary of shape, date range and asset names.

        Returns:
            pl.DataFrame: One row per asset with columns: asset, start, end,
            rows, has_benchmark.

        """
        date_column = self.date_col[0]
        start = self.index[date_column].min()
        end = self.index[date_column].max()
        rows = len(self.index)
        return pl.DataFrame(
            {
                "asset": self.returns.columns,
                "start": [start] * len(self.returns.columns),
                "end": [end] * len(self.returns.columns),
                "rows": [rows] * len(self.returns.columns),
                "has_benchmark": [self.benchmark is not None] * len(self.returns.columns),
            }
        )

    @property
    def _periods_per_year(self) -> float:
        """Estimate the number of periods per year based on average frequency in the index.

        For temporal (Date/Datetime) indices, computes the mean gap between observations
        and converts to an annualised period count (e.g. ~252 for daily, ~52 for weekly).

        For integer indices (date-free portfolios), falls back to 252 trading days per year
        because integer diffs have no time meaning.
        """
        datetime_col = self.index[self.index.columns[0]]

        if not datetime_col.dtype.is_temporal():
            return 252.0

        sorted_dt = datetime_col.sort()
        diffs = sorted_dt.diff().drop_nulls()
        mean_diff = diffs.mean()

        if isinstance(mean_diff, timedelta):
            seconds = mean_diff.total_seconds()
        else:  # pragma: no cover  # Polars always returns timedelta for temporal diff
            seconds = cast(float, mean_diff) if mean_diff is not None else 1.0

        return (365 * 24 * 60 * 60) / seconds

    def items(self) -> Iterator[tuple[str, pl.Series]]:
        """Iterate over all assets and their corresponding data series.

        This method provides a convenient way to iterate over all assets in the data,
        yielding each asset name and its corresponding data series.

        Yields:
            tuple[str, pl.Series]: A tuple containing the asset name and its data series.

        """
        matrix = self.all

        for col in self.assets:
            yield col, matrix.get_column(col)
