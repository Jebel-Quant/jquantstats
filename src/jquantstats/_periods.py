"""Grouping of dated rows by calendar period.

Shared by `Portfolio.monthly`, `Data.resample`, `group_returns` and the monthly
charts, so that all of them assign a date to the same period.
"""

from __future__ import annotations

from collections.abc import Iterable

import polars as pl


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
