"""Rolling windows over returns that may be missing on some rows.

Shared by the rolling statistics, the rolling charts and the utils. A window
counts rows, and its value is computed from the returns that exist in it. A
missing return, for example on a weekend, therefore does not empty the window.
"""

from __future__ import annotations

import sys
from numbers import Integral

import polars as pl

from .exceptions import NonPositiveWindowError

# A range below this multiple of the largest value is rounding noise.
_NOISE = 10.0 * sys.float_info.epsilon


def require_window(window: int, name: str = "window") -> None:
    """Raise unless *window* is a positive integer.

    Args:
        window: The window size. Integers of numpy are accepted as well.
        name: Name of the parameter, for the error message.

    Raises:
        NonPositiveWindowError: If *window* is not a positive integer.

    Examples:
        >>> require_window(20)
        >>> require_window(0, "rolling_period")
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.NonPositiveWindowError: rolling_period must be a positive integer
    """
    if not isinstance(window, Integral) or window <= 0:
        raise NonPositiveWindowError(name)


def in_full_window(value: pl.Expr, series: pl.Expr, window: int) -> pl.Expr:
    """Keep *value* where the trailing window lies between the first and last entry of *series*.

    An asset can start later or end earlier than the others. Without this check
    its first and last windows would hold only a few returns.

    Args:
        value: The rolling metric.
        series: The series it is computed from, null where an entry is missing.
        window: Trailing window size in rows.

    Returns:
        The metric, null on all other rows.

    Examples:
        >>> frame = pl.DataFrame({"x": [None, 1.0, None, 2.0, None]})
        >>> frame.select(in_full_window(pl.lit(7.0), pl.col("x"), 2).alias("x"))["x"].to_list()
        [None, None, 7.0, 7.0, None]
    """
    row = pl.int_range(pl.len())
    entries = row.filter(series.is_not_null())
    return pl.when(row.is_between(entries.min() + window - 1, entries.max())).then(value)


def rolling_mean(series: pl.Expr, window: int) -> pl.Expr:
    """Average the entries of *series* that exist in the trailing window.

    Args:
        series: The series, null where an entry is missing.
        window: Trailing window size in rows.

    Returns:
        The rolling mean, null for incomplete windows and for those without an entry.

    Examples:
        >>> frame = pl.DataFrame({"x": [1.0, None, 3.0, 5.0]})
        >>> frame.select(rolling_mean(pl.col("x"), 2).alias("x"))["x"].to_list()
        [None, 1.0, 3.0, 4.0]
    """
    return in_full_window(series.rolling_mean(window, min_samples=1), series, window)


def rolling_std(series: pl.Expr, window: int) -> pl.Expr:
    """Compute the standard deviation of the entries that exist in the trailing window.

    Args:
        series: The series, null where an entry is missing.
        window: Trailing window size in rows.

    Returns:
        The rolling standard deviation, null for incomplete windows and for
        those with fewer than two entries.

    Examples:
        >>> frame = pl.DataFrame({"x": [1.0, None, 1.0, 1.0]})
        >>> frame.select(rolling_std(pl.col("x"), 3).alias("x"))["x"].to_list()
        [None, None, 0.0, 0.0]
    """
    return in_full_window(series.rolling_std(window, min_samples=1), series, window)


def rolling_alpha_beta(asset: str, benchmark: str, window: int) -> tuple[pl.Expr, pl.Expr]:
    """Regress *asset* on *benchmark* over the trailing window.

    Only the rows on which both have a return are used.

    Args:
        asset: Asset column name.
        benchmark: Benchmark column name.
        window: Trailing window size in rows.

    Returns:
        The alpha per period and the beta, both NaN for windows with a constant
        benchmark.
    """
    both = pl.col(asset).is_not_null() & pl.col(benchmark).is_not_null()
    x, y = (pl.when(both).then(pl.col(name)) for name in (asset, benchmark))
    mean_x, mean_y = rolling_mean(x, window), rolling_mean(y, window)
    covariance = rolling_mean(x * y, window) - mean_x * mean_y
    variance = rolling_mean(y**2, window) - mean_y**2
    beta = undefined_if_constant(covariance / variance, y, window)
    return mean_x - beta * mean_y, beta


def undefined_if_constant(value: pl.Expr, series: pl.Expr, window: int) -> pl.Expr:
    """Replace *value* with NaN where *series* is constant over the trailing window.

    Dividing by the standard deviation or variance of such a window gives
    infinity or rounding noise instead of "undefined". This compares the largest
    and smallest value of the window. Its rolling standard deviation is no
    reliable sign, as it keeps rounding errors from earlier windows.

    Args:
        value: The rolling metric.
        series: The series whose dispersion the metric divides by.
        window: Trailing window size in rows.

    Returns:
        The metric, NaN for constant windows and null for incomplete ones.

    Examples:
        >>> frame = pl.DataFrame({"x": [1.0, 2.0, 2.0]})
        >>> frame.select(undefined_if_constant(pl.lit(7.0), pl.col("x"), 2))["literal"].to_list()
        [None, 7.0, nan]
    """
    top = series.rolling_max(window, min_samples=1)
    bottom = series.rolling_min(window, min_samples=1)
    constant = (top - bottom) <= _NOISE * pl.max_horizontal(top.abs(), bottom.abs())
    return in_full_window(pl.when(constant).then(pl.lit(float("nan"))).otherwise(value), series, window)
