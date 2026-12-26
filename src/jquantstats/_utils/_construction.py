"""Frame-construction and interpolation helpers for building `Data` objects.

These free functions carry the returns/prices ingestion logic that used to live
inline in ``data.py``: native-frame coercion, null handling, interior
interpolation, risk-free subtraction, date-column validation, and
returns/benchmark alignment. Keeping them here shrinks ``data.py`` and isolates
the construction concern from the `Data` container itself.
"""

from __future__ import annotations

import warnings
from typing import Literal

import narwhals as nw
import polars as pl
import polars.selectors as cs

from .._types import NativeFrame
from ..exceptions import (
    BenchmarkAlignmentWarning,
    DuplicateDateError,
    InvalidDateColumnError,
    MissingDateColumnError,
    MissingRiskFreeRateError,
    NonNumericColumnError,
    NullsInReturnsError,
    TimeZoneMismatchError,
    UnusablePriceError,
)

__all__ = [
    "interpolate",
]

#: The canonical name of the date column on every `Data` object, matching the
#: name the `Portfolio` internals already enforce. Inputs are renamed to it once
#: at construction so that ``data.index.columns[0]`` is the same string however
#: the object was built.
DATE_COLUMN = "date"

# Year first, so the order of day and month is not in doubt.
_YEAR_FIRST = r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}"


def _is_text(dtype: pl.DataType) -> bool:
    """Return whether *dtype* holds text, including categorical text."""
    return isinstance(dtype, pl.String | pl.Categorical | pl.Enum)


def _text_to_dates(series: pl.Series) -> pl.Series | None:
    """Parse year-first text such as ``2023-12-31`` or ``2023/12/31 16:00``.

    Args:
        series: A text column.

    Returns:
        pl.Series | None: The column as ``Date``, or as ``Datetime`` when it
        has times; ``None`` unless every non-null value parses.
    """
    text = series.cast(pl.String)
    if text.null_count() == text.len() or not text.str.contains(_YEAR_FIRST).all():
        return None
    parsed = text.str.to_date(strict=False)
    if parsed.null_count() > text.null_count():
        try:
            parsed = text.str.to_datetime(strict=False)
        except pl.exceptions.ComputeError:  # no known date format fits
            return None
    return parsed if parsed.null_count() == text.null_count() else None


def _looks_like_yyyymmdd(series: pl.Series) -> bool:
    """Return whether every value of an integer column reads as a ``YYYYMMDD`` date from 1900 to 2100."""
    values = series.drop_nulls()
    if values.is_empty() or not values.is_between(19000101, 21001231).all():
        return False
    return values.cast(pl.String).str.to_date("%Y%m%d", strict=False).null_count() == 0


def _parse_date_column(frame: pl.DataFrame, frame_name: str, column: str) -> pl.DataFrame:
    """Make sure *column* holds real dates or plain row numbers.

    Text left as it is would be treated as an undated index, and every
    annualised statistic would then assume 252 periods per year.

    Args:
        frame: The frame holding the date column.
        frame_name: Descriptive name used in the error message.
        column: Name of the date column.

    Returns:
        pl.DataFrame: *frame*, with year-first text parsed into dates.

    Raises:
        InvalidDateColumnError: If the column holds any other text, or whole
            numbers that look like ``YYYYMMDD`` dates.
    """
    series = frame[column]
    if _is_text(series.dtype) and series.null_count() < series.len():
        parsed = _text_to_dates(series)
        if parsed is None:
            raise InvalidDateColumnError(frame_name, column, str(series.drop_nulls()[0]))
        return frame.with_columns(parsed.alias(column))
    if series.dtype.is_integer() and _looks_like_yyyymmdd(series):
        raise InvalidDateColumnError(frame_name, column, int(series.drop_nulls()[0]))
    return frame


def _to_polars(df: NativeFrame) -> pl.DataFrame:
    """Convert any narwhals-compatible DataFrame to a polars DataFrame, with NaN as null."""
    frame = df if isinstance(df, pl.DataFrame) else nw.from_native(df, eager_only=True).to_polars()
    return _nan_to_null(frame)


def _nan_to_null(frame: pl.DataFrame) -> pl.DataFrame:
    """Turn every NaN into null, so that NaN counts as a missing value.

    Polars sorts NaN above all numbers and carries it through cumulative
    products, so a NaN return would count as a gain and hide later drawdowns.
    """
    return frame.with_columns(cs.float().fill_nan(None))


def _value_columns(dframe: pl.DataFrame, date_col: str) -> list[str]:
    """Return every column of *dframe* except the date column."""
    return [c for c in dframe.columns if c != date_col]


def _reject_non_numeric_columns(frame: pl.DataFrame, frame_name: str, date_col: str) -> None:
    """Require every column except the dates to be numeric.

    A column without any value has no type, and is accepted.

    Args:
        frame: A returns, price, benchmark or risk-free frame.
        frame_name: Descriptive name used in the error message.
        date_col: Name of the date column.

    Raises:
        NonNumericColumnError: If there is another column.
    """
    for column in _value_columns(frame, date_col):
        dtype = frame.schema[column]
        if not dtype.is_numeric() and dtype != pl.Null:
            raise NonNumericColumnError(frame_name, column, dtype)


def _columns_with_nulls(dframe: pl.DataFrame, value_cols: list[str]) -> list[str]:
    """Return the subset of *value_cols* that contain at least one null."""
    null_counts = dframe.select(value_cols).null_count().row(0)
    return [col for col, count in zip(value_cols, null_counts, strict=False) if count > 0]


def _apply_null_strategy(
    dframe: pl.DataFrame,
    date_col: str,
    frame_name: str,
    null_strategy: Literal["raise", "drop", "forward_fill"] | None,
) -> pl.DataFrame:
    """Check for nulls in *dframe* and apply *null_strategy*.

    Args:
        dframe (pl.DataFrame): DataFrame to inspect. The date column is
            excluded from the null scan.
        date_col (str): Name of the column to treat as the date index
            (excluded from null check).
        frame_name (str): Descriptive name used in the error message
            (e.g. ``"returns"``).
        null_strategy ({"raise", "drop", "forward_fill"} | None): How to
            handle null values:

            - ``None`` — leave nulls as they are; the statistics skip them.
            - ``"raise"`` — raise `NullsInReturnsError` if any null is found.
            - ``"drop"`` — drop every row that contains at least one null.
            - ``"forward_fill"`` — fill each null with the most recent
              non-null value in the same column.

    Returns:
        pl.DataFrame: The original DataFrame (``None`` / ``"raise"``), a
        filtered DataFrame (``"drop"``), or a filled DataFrame
        (``"forward_fill"``).

    Raises:
        NullsInReturnsError: When *null_strategy* is ``"raise"`` and nulls
            are present.

    """
    if null_strategy is None:
        return dframe

    value_cols = _value_columns(dframe, date_col)
    cols_with_nulls = _columns_with_nulls(dframe, value_cols)

    if not cols_with_nulls:
        return dframe

    if null_strategy == "raise":
        raise NullsInReturnsError(frame_name, cols_with_nulls)
    if null_strategy == "drop":
        return dframe.drop_nulls(subset=value_cols)
    # forward_fill
    return dframe.with_columns(pl.col(value_cols).forward_fill())


def interpolate(df: pl.DataFrame) -> pl.DataFrame:
    """Forward-fill numeric columns only between first and last non-null values.

    Deprecated: it fills gaps of any length, which hides missing prices. Pass
    ``max_gap`` to `Data.from_prices` or to a ``from_...`` constructor of
    `Portfolio` instead. It will be removed in the next minor release.

    For each numeric column, forward-fill is applied strictly within the span
    bounded by its first and last non-null samples. Values outside this span
    are left as-is (including leading/trailing nulls). Non-numeric columns are
    returned unchanged.

    Args:
        df: Input frame possibly containing nulls.

    Returns:
        pl.DataFrame: Frame where numeric columns have been interior-forward-
        filled; schema and dtypes of the original columns are preserved.

    Examples:
        >>> import polars as pl
        >>> from jquantstats import interpolate
        >>> df = pl.DataFrame({"a": [None, 1.0, None, 3.0, None], "b": ["x", "y", "z", "w", "v"]})
        >>> result = interpolate(df)

        The interior null is filled; the leading and trailing ones are left alone:

        >>> result["a"].to_list()
        [None, 1.0, 1.0, 3.0, None]

        Non-numeric columns pass through untouched:

        >>> result["b"].to_list()
        ['x', 'y', 'z', 'w', 'v']

    """
    warnings.warn(
        "interpolate is deprecated and will be removed in the next minor release. It fills gaps of any length. "
        "To fill short gaps in prices, pass max_gap to Data.from_prices or to a from_... constructor of Portfolio.",
        DeprecationWarning,
        stacklevel=2,
    )
    # Choose a temp column name guaranteed not to collide with any user column.
    tmp_col = "__row_idx__"
    while tmp_col in df.columns:
        tmp_col = f"_{tmp_col}_"

    out = []

    for col in df.columns:
        s = df[col]
        if s.dtype.is_numeric():
            non_null_mask = s.is_not_null()
            if non_null_mask.any():
                _fwd = non_null_mask.arg_max()
                _rev = non_null_mask.reverse().arg_max()
                if _fwd is None or _rev is None:  # pragma: no cover
                    out.append(pl.col(col))
                    continue
                first_valid_idx = _fwd
                last_valid_idx = len(s) - 1 - _rev
            else:
                out.append(pl.col(col))
                continue

            mask = (pl.col(tmp_col) >= pl.lit(first_valid_idx)) & (pl.col(tmp_col) <= pl.lit(last_valid_idx))
            filled_col = pl.when(mask).then(pl.col(col).fill_null(strategy="forward")).otherwise(pl.col(col)).alias(col)
            out.append(filled_col)
        else:
            out.append(pl.col(col))

    return df.with_columns(pl.int_range(0, df.height).alias(tmp_col)).select(out)


def _subtract_risk_free(dframe: pl.DataFrame, rf: float | pl.DataFrame, date_col: str) -> pl.DataFrame:
    """Subtract the risk-free rate from all numeric columns in the DataFrame.

    Args:
        dframe (pl.DataFrame): DataFrame containing returns data with a date
            column and one or more numeric columns representing asset returns.
        rf (float | pl.DataFrame): Risk-free rate to subtract from returns.

            - If float: A constant risk-free rate applied to all dates.
            - If pl.DataFrame: A DataFrame with a date column and a second
              column containing time-varying risk-free rates.

        date_col (str): Name of the date column in both DataFrames for
            joining when rf is a DataFrame.

    Returns:
        pl.DataFrame: DataFrame with the risk-free rate subtracted from all
        numeric columns, preserving the original column names.

    Raises:
        MissingRiskFreeRateError: If *rf* has no rate for a date.

    """
    if isinstance(rf, float):
        rf_dframe = dframe.select([pl.col(date_col), pl.lit(rf).alias("rf")])
    else:
        if not isinstance(rf, pl.DataFrame):
            raise TypeError("rf must be a float or DataFrame")  # noqa: TRY003
        if rf.columns[1] != "rf":
            warnings.warn(
                f"Risk-free rate column '{rf.columns[1]}' has been renamed to 'rf' for internal alignment.",
                stacklevel=3,
            )
        rf_dframe = rf.rename({rf.columns[1]: "rf"}) if rf.columns[1] != "rf" else rf

        rates = dframe.select(date_col).join(rf_dframe, on=date_col, how="left", maintain_order="left")
        missing = rates.filter(pl.col("rf").cast(pl.Float64).fill_nan(None).is_null())
        if not missing.is_empty():
            raise MissingRiskFreeRateError(missing[date_col][0], missing.height)

    dframe = dframe.join(rf_dframe, on=date_col, how="inner")
    return dframe.select(
        [pl.col(date_col)]
        + [(pl.col(col) - pl.col("rf")).alias(col) for col in dframe.columns if col not in {date_col, "rf"}]
    )


def _canonicalise_date_column(frame: pl.DataFrame, frame_name: str, date_col: str | None) -> tuple[pl.DataFrame, str]:
    """Resolve *frame*'s date column and rename a temporal one to `DATE_COLUMN`.

    When *date_col* is ``None`` the date column is auto-detected as the first
    temporal column of *frame*, matching what `Portfolio` does at construction.
    An explicit *date_col* may also name year-first text, which is parsed, or
    plain row numbers. Row numbers keep their own column name, since calling
    an integer axis ``'date'`` would be a lie.

    Args:
        frame: A returns, prices, benchmark or risk-free frame.
        frame_name: Descriptive name used in the error message (e.g. ``"returns"``).
        date_col: Name of the date column, or ``None`` to auto-detect it.

    Returns:
        tuple[pl.DataFrame, str]: The frame and the name its date column now
        carries — ``'date'`` for a temporal axis, the nominated name otherwise.

    Raises:
        MissingDateColumnError: If *date_col* is not a column of *frame*, or —
            when auto-detecting — if *frame* has no temporal column at all.
        InvalidDateColumnError: If *date_col* holds other text, or whole
            numbers that look like dates.
    """
    if date_col is None:
        temporal = [name for name, dtype in frame.schema.items() if dtype.is_temporal()]
        if not temporal:
            raise MissingDateColumnError(frame_name, available=list(frame.columns))
        source = temporal[0]
    elif date_col not in frame.columns:
        raise MissingDateColumnError(frame_name, column=date_col, available=list(frame.columns))
    else:
        source = date_col
        frame = _parse_date_column(frame, frame_name, source)

    if source == DATE_COLUMN or not frame.schema[source].is_temporal():
        return frame, source
    return frame.rename({source: DATE_COLUMN}), DATE_COLUMN


def _reject_duplicate_dates(frame: pl.DataFrame, frame_name: str, date_col: str) -> None:
    """Reject a frame in which a date occurs more than once.

    The frames are joined on their dates, and a repeated date would multiply rows.

    Args:
        frame: Frame to check.
        frame_name: Descriptive name of the frame, used in the error.
        date_col: Name of the date column.

    Raises:
        DuplicateDateError: If a date is repeated.
    """
    dates = frame[date_col]
    repeated = dates.filter(dates.is_duplicated())
    if not repeated.is_empty():
        raise DuplicateDateError(frame_name, date_col, repeated[0])


def _match_dates(dates: pl.Series, dtype: pl.DataType, frame_name: str, reference_name: str) -> pl.Series:
    """Convert *dates* to the date type of another frame, so that both can be joined.

    A date equals the datetime at midnight of that day, in the time zone of
    the datetime. A datetime that *dtype* cannot hold exactly, such as 16:00
    as a date, equals none of the other dates and becomes null.

    Args:
        dates: The date column of the frame to align.
        dtype: The type of the date column it is joined with.
        frame_name: Descriptive name of the frame, used in the error.
        reference_name: Descriptive name of the other frame, used in the error.

    Returns:
        pl.Series: The dates as *dtype*, or unchanged if either is a row number.

    Raises:
        TimeZoneMismatchError: If only one of the two has datetimes with a time zone.
    """
    source = dates.dtype
    if source == dtype or not all(isinstance(kind, pl.Date | pl.Datetime) for kind in (source, dtype)):
        return dates
    if isinstance(source, pl.Datetime) and isinstance(dtype, pl.Datetime):
        if (source.time_zone is None) != (dtype.time_zone is None):
            raise TimeZoneMismatchError(frame_name, source.time_zone, reference_name, dtype.time_zone)
    elif isinstance(dtype, pl.Datetime):
        midnight = dates.cast(pl.Datetime(dtype.time_unit))
        return midnight.dt.replace_time_zone(dtype.time_zone, ambiguous="earliest", non_existent="null")
    else:
        dates = dates.dt.replace_time_zone(None)
    converted = dates.cast(dtype)
    exact = converted.cast(dates.dtype) == dates
    return converted.to_frame("date").select(pl.when(exact).then("date")).to_series().alias(dates.name)


def _align_returns_benchmark(
    returns_pl: pl.DataFrame, benchmark_pl: pl.DataFrame, date_col: str
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Inner-join returns and benchmark on their common dates.

    Args:
        returns_pl: Returns frame with a *date_col* column.
        benchmark_pl: Benchmark frame with a *date_col* column.
        date_col: The shared date column name.

    Returns:
        The two frames filtered to their overlapping dates.

    Raises:
        ValueError: If the frames share no dates.

    Warns:
        BenchmarkAlignmentWarning: If aligning drops rows from either frame.
    """
    joined_dates = returns_pl.join(benchmark_pl, on=date_col, how="inner").select(date_col)
    if joined_dates.is_empty():
        raise ValueError("No overlapping dates between returns and benchmark.")  # noqa: TRY003
    dropped_returns = returns_pl.height - joined_dates.height
    dropped_benchmark = benchmark_pl.height - joined_dates.height
    if dropped_returns > 0 or dropped_benchmark > 0:
        warnings.warn(
            f"Aligning returns and benchmark on common dates dropped "
            f"{dropped_returns} of {returns_pl.height} returns row(s) and "
            f"{dropped_benchmark} of {benchmark_pl.height} benchmark row(s); "
            f"{joined_dates.height} row(s) remain. Pass a benchmark covering "
            f"the same dates as the returns to avoid this.",
            BenchmarkAlignmentWarning,
            stacklevel=2,
        )
    returns_pl = returns_pl.join(joined_dates, on=date_col, how="inner")
    benchmark_pl = benchmark_pl.join(joined_dates, on=date_col, how="inner")
    return returns_pl, benchmark_pl


def _reject_unusable_prices(frame: pl.DataFrame, frame_name: str, date_col: str) -> None:
    """Reject prices of zero or infinity, after which no return can be computed.

    Args:
        frame: Price-level frame with a *date_col* column and asset columns.
        frame_name: Descriptive name of the frame, used in the error.
        date_col: Name of the date column.

    Raises:
        UnusablePriceError: If there is such a price.
    """
    for asset in _value_columns(frame, date_col):
        price = frame[asset].cast(pl.Float64)
        unusable = ((price == 0.0) | price.is_infinite()).fill_null(False).arg_true()
        if not unusable.is_empty():
            row = unusable[0]
            raise UnusablePriceError(frame_name, asset, price[row], frame[date_col][row])


def _handle_missing_prices(
    prices: pl.DataFrame,
    benchmark: pl.DataFrame | None,
    date_col: str,
    null_strategy: Literal["raise", "drop"] | None,
) -> tuple[pl.DataFrame, pl.DataFrame | None]:
    """Reject missing prices or drop their dates, before prices become returns.

    Short gaps are filled before this, see ``max_gap``. Dropping returns instead of prices would
    lose the price move across the gap.

    Args:
        prices: Price-level frame.
        benchmark: Benchmark prices, if any.
        date_col: Name of the date column in both frames.
        null_strategy: ``"raise"``, ``"drop"``, or ``None`` to leave the prices as
            they are.

    Returns:
        Both frames. ``"drop"`` removes a date from both if a price is missing
        in either, so that the returns of both cover the same periods.

    Raises:
        ValueError: If *null_strategy* is anything else.
        NullsInReturnsError: If *null_strategy* is ``"raise"`` and a price is missing.
        TimeZoneMismatchError: If only one of the frames has datetimes with a time zone.
    """
    if null_strategy is None:
        return prices, benchmark
    if null_strategy not in ("raise", "drop"):
        raise ValueError(  # noqa: TRY003
            f"null_strategy must be 'raise', 'drop' or None for prices, got {null_strategy!r}. "
            "To fill short gaps, pass max_gap."
        )
    frames = {"prices": prices} if benchmark is None else {"prices": prices, "benchmark": benchmark}
    gaps: dict[str, pl.Series] = {}
    for name, frame in frames.items():
        value_cols = _value_columns(frame, date_col)
        cols_with_nulls = _columns_with_nulls(frame, value_cols)
        if cols_with_nulls and null_strategy == "raise":
            raise NullsInReturnsError(name, cols_with_nulls, prices=True)
        gaps[name] = frame.filter(pl.any_horizontal(pl.col(value_cols).is_null()))[date_col]

    def without_gaps(name: str, frame: pl.DataFrame) -> pl.DataFrame:
        """Drop the dates on which either frame misses a price."""
        for other, dates in gaps.items():
            missing = _match_dates(dates, frame.schema[date_col], other, name).to_frame()
            frame = frame.join(missing, on=date_col, how="anti", maintain_order="left")
        return frame

    return without_gaps("prices", prices), None if benchmark is None else without_gaps("benchmark", benchmark)


def _prices_to_returns(frame: pl.DataFrame, date_col: str) -> pl.DataFrame:
    """Convert a price-level frame to a returns frame via percentage change.

    The first row is dropped because no prior price is available to compute a
    return for it.

    Args:
        frame: Price-level frame with a *date_col* column and asset columns.
            Callers canonicalise the date column first, so its presence is a
            precondition here rather than something re-checked.
        date_col: Name of the date column (passed through unchanged).

    Returns:
        pl.DataFrame: Returns frame with the same columns as *frame*, one row
        shorter.
    """
    asset_cols = _value_columns(frame, date_col)
    return frame.with_columns([pl.col(c).pct_change().alias(c) for c in asset_cols]).slice(1)
