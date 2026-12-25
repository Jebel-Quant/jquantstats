"""Grouping of dated rows by calendar period.

Shared by `Portfolio.monthly`, `Data.resample`, `group_returns` and the monthly
charts, so that all of them assign a date to the same period.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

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
