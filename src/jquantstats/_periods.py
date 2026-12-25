"""Grouping of dated rows by calendar period.

Shared by `Portfolio.monthly`, `Data.resample` and the monthly charts, so that
all of them assign a date to the same period.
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
