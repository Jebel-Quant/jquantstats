"""Check for rolling windows in which a series does not vary.

Shared by the rolling statistics and the rolling charts. Dividing by the
standard deviation or variance of such a window gives infinity or rounding
noise instead of "undefined".
"""

from __future__ import annotations

import sys

import polars as pl

# A range below this multiple of the largest value is rounding noise.
_NOISE = 10.0 * sys.float_info.epsilon


def undefined_if_constant(value: pl.Expr, column: str, window: int) -> pl.Expr:
    """Replace *value* with NaN where *column* is constant over the trailing window.

    This compares the largest and smallest value of the window. Its rolling
    standard deviation is no reliable sign, as it keeps rounding errors from
    earlier windows.

    Args:
        value: The rolling metric.
        column: The column whose dispersion the metric divides by.
        window: Trailing window size in rows.

    Returns:
        The metric, NaN for constant windows and null for incomplete ones.

    Examples:
        >>> frame = pl.DataFrame({"x": [1.0, 2.0, 2.0]})
        >>> frame.select(undefined_if_constant(pl.lit(7.0), "x", 2))["literal"].to_list()
        [7.0, 7.0, nan]
    """
    top = pl.col(column).rolling_max(window_size=window)
    bottom = pl.col(column).rolling_min(window_size=window)
    constant = (top - bottom) <= _NOISE * pl.max_horizontal(top.abs(), bottom.abs())
    return pl.when(constant).then(pl.lit(float("nan"))).otherwise(value)
