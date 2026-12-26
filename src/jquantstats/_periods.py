"""Grouping of dated rows by calendar period, and checks of numeric parameters.

The grouping is shared by `Portfolio.monthly`, `Data.resample`, `group_returns`
and the monthly charts, so that all of them assign a date to the same period.
`returns_per_year`, `resolve_periods` and `require_fraction` check what the metrics are given.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from numbers import Real

import polars as pl

from .exceptions import DatesRequiredError

# The names of a frequency: pandas style, a word, or a Polars interval.
_FREQUENCIES = {
    "W": "1w",
    "ME": "1mo",
    "QE": "3mo",
    "YE": "1y",
    "weekly": "1w",
    "monthly": "1mo",
    "quarterly": "3mo",
    "yearly": "1y",
    "annual": "1y",
    "1w": "1w",
    "1mo": "1mo",
    "3mo": "3mo",
    "1q": "3mo",
    "1y": "1y",
}

_POLARS_INTERVAL = re.compile(r"([0-9]+(ns|us|ms|mo|[smhdwqy]))+")


def frequency_interval(name: str) -> str:
    """Return the Polars interval of a frequency.

    Args:
        name: Weekly, monthly, quarterly or yearly, as a pandas-style name, a
            word in any case, or a Polars interval.

    Returns:
        The interval, such as ``"1mo"``.

    Raises:
        ValueError: If the name is unknown.

    Examples:
        >>> [frequency_interval(name) for name in ("ME", "monthly", "1mo")]
        ['1mo', '1mo', '1mo']
    """
    interval = _FREQUENCIES.get(name) or _FREQUENCIES.get(name.lower())
    if interval is None:
        raise ValueError(f"aggregate must be one of {list(_FREQUENCIES)}, got {name!r}")  # noqa: TRY003
    return interval


def period_interval(name: str) -> str:
    """Return the Polars interval of a period, which may have any length.

    Args:
        name: A name that `frequency_interval` accepts, ``"daily"``, or any
            other Polars interval, such as ``"2w"``.

    Returns:
        The interval.

    Raises:
        ValueError: If the name is neither.

    Examples:
        >>> [period_interval(name) for name in ("ME", "daily", "2w")]
        ['1mo', '1d', '2w']
    """
    if name.lower() == "daily":
        return "1d"
    if name not in _FREQUENCIES and _POLARS_INTERVAL.fullmatch(name):
        return name
    try:
        return frequency_interval(name)
    except ValueError:
        accepted = ["daily", *_FREQUENCIES]
        raise ValueError(f"period must be one of {accepted} or a Polars interval such as '2w', got {name!r}") from None  # noqa: TRY003


def require_dates(index: pl.Series, method: str) -> None:
    """Check that the data has dates, which periods of the calendar need.

    Args:
        index: The index of the data: dates, or row numbers.
        method: Name of the method that needs dates, for the error message.

    Raises:
        DatesRequiredError: If the index has no dates.

    Examples:
        >>> from datetime import date
        >>> require_dates(pl.Series([date(2024, 1, 31)]), "monthly_returns")
    """
    if not index.dtype.is_temporal():
        raise DatesRequiredError(method)


def aggregate_periods(frame: pl.DataFrame, date_col: str, every: str, exprs: Iterable[pl.Expr]) -> pl.DataFrame:
    """Aggregate the rows of each period, such as a calendar month or year.

    A period includes its first day, and is labelled with its last date in the
    data. This keeps the label inside the period, unlike the start of the next
    one.

    Args:
        frame: Frame sorted by *date_col*.
        date_col: Name of the date column.
        every: Length of a period, as a Polars interval (e.g. ``"1mo"``).
        exprs: Aggregations, one per output column.

    Returns:
        One row per period that has data, with *date_col* first.

    Examples:
        >>> from datetime import date
        >>> dates = [date(2024, 1, 30), date(2024, 1, 31), date(2024, 2, 1)]
        >>> frame = pl.DataFrame({"date": dates, "x": [1, 2, 3]})
        >>> aggregate_periods(frame, "date", "1mo", [pl.col("x").sum()]).rows()
        [(datetime.date(2024, 1, 31), 3), (datetime.date(2024, 2, 1), 3)]
    """
    last = "__last_date__"
    grouped = frame.group_by_dynamic(date_col, every=every).agg(pl.col(date_col).last().alias(last), *exprs)
    return grouped.drop(date_col).rename({last: date_col})


def period_return(col: str, *, compounded: bool = True) -> pl.Expr:
    """Return the total return of *col* within a period, to use with `aggregate_periods`.

    Empty returns are skipped. A period without any return stays empty: a
    return of 0% would count as a real observation later on.

    Args:
        col: Name of the column with returns.
        compounded: Compound the returns when True, add them up when False.

    Returns:
        An aggregation named *col*.

    Examples:
        >>> frame = pl.DataFrame({"g": [1, 1, 2], "x": [0.5, None, None]}, schema_overrides={"x": pl.Float64})
        >>> frame.group_by("g", maintain_order=True).agg(period_return("x"))["x"].to_list()
        [0.5, None]
    """
    returns = pl.col(col)
    total = (returns + 1.0).product() - 1.0 if compounded else returns.sum()
    return pl.when(returns.count() > 0).then(total).alias(col)


def returns_per_year(rows_per_year: float, series: pl.Series) -> float:
    """Return how many returns *series* has per year.

    A row without a return, for example on a weekend, takes time but adds no
    return. The mean and the standard deviation of the returns must therefore
    be annualised with the number of returns and not with the number of rows.

    Args:
        rows_per_year: Number of rows per year.
        series: The returns, null where one is missing.

    Returns:
        *rows_per_year* times the share of rows that have a return, between the
        first and the last one. With fewer than two returns, *rows_per_year*.

    Examples:
        >>> returns_per_year(365.0, pl.Series([0.01, 0.02, 0.01]))
        365.0
        >>> returns_per_year(365.0, pl.Series([None, 0.01, None, 0.02, None, 0.01]))
        182.5
    """
    rows = series.is_not_null().arg_true()
    if len(rows) < 2:
        return rows_per_year
    return rows_per_year * float((len(rows) - 1) / (rows[-1] - rows[0]))


def resolve_periods(periods: int | float | None, default: float, name: str = "periods") -> int | float:
    """Return the number of periods per year to annualise with.

    Args:
        periods: The number given by the caller, or None for the default.
        default: The number inferred from the data.
        name: Name of the parameter, for the error message.

    Returns:
        *periods*, or *default* if it is None.

    Raises:
        TypeError: If *periods* is not a number.
        ValueError: If *periods* is not positive and finite.

    Examples:
        >>> resolve_periods(None, 252.0), resolve_periods(12, 252.0)
        (252.0, 12)
        >>> resolve_periods(0, 252.0)
        Traceback (most recent call last):
            ...
        ValueError: periods must be a positive finite number, got 0
    """
    if periods is None:
        return default
    if not isinstance(periods, Real):
        raise TypeError(f"{name} must be a number, got {type(periods).__name__}")  # noqa: TRY003
    if not (periods > 0 and math.isfinite(periods)):
        raise ValueError(f"{name} must be a positive finite number, got {periods!r}")  # noqa: TRY003
    return periods


def require_fraction(name: str, value: float) -> None:
    """Raise unless *value* lies between 0 and 1, both included.

    Args:
        name: Name of the parameter, for the error message.
        value: The quantile, tail probability or confidence level.

    Raises:
        ValueError: If *value* is outside 0 to 1, or NaN.

    Examples:
        >>> require_fraction("alpha", 0.05)
        >>> require_fraction("alpha", 1.5)
        Traceback (most recent call last):
            ...
        ValueError: alpha must be between 0 and 1, got 1.5
    """
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be between 0 and 1, got {value!r}")  # noqa: TRY003
