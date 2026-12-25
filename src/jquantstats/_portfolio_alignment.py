"""Bring positions and weights, which may skip dates, to the rows of the prices."""

from __future__ import annotations

import polars as pl

from ._portfolio_dates import _DATE_COLUMN, _check_date_order, _normalise_date_column, _wall_clock
from .exceptions import DateMismatchError, RowCountMismatchError


def _check_known_dates(expected: list[object], actual: list[object], frame: pl.DataFrame, frame_name: str) -> None:
    """Require that every date of *frame* is a date of the prices.

    Args:
        expected: Dates of the prices, in a form that compares across date types.
        actual: Dates of *frame*, in the same form.
        frame: Positions or weights, whose own date is shown in the error.
        frame_name: Descriptive name of that frame, used in the error.

    Raises:
        DateMismatchError: If a date is missing or is not one of the prices.
    """
    known = set(expected) - {None}
    unknown = next((row for row, day in enumerate(actual) if day not in known), None)
    if unknown is not None:
        raise DateMismatchError(frame_name, unknown, None, frame[_DATE_COLUMN][unknown])


def _align_to_prices(
    prices: pl.DataFrame, frame: pl.DataFrame, frame_name: str, *, carry_forward: bool = True
) -> pl.DataFrame:
    """Bring positions or weights to the rows of *prices*.

    If both frames have dates, those of *frame* may be some of the dates of
    *prices*. Without dates, the frames are paired by position.

    Args:
        prices: Price frame, with or without dates.
        frame: Positions or weights.
        frame_name: Descriptive name of that frame, used in the error.
        carry_forward: Whether a date without a row repeats the row before it.
            Otherwise, and before the first row, the values are null. An empty
            value in a row of *frame* is kept as it is.

    Returns:
        *frame* with one row per row of *prices* and its dates in ``'date'``.

    Raises:
        RowCountMismatchError: If a frame has no dates and the lengths differ.
        DuplicateDateError: If a date is repeated in either frame.
        UnsortedDatesError: If the dates of either frame are not in ascending order.
        DateMismatchError: If *frame* has a date that *prices* does not have.
    """
    prices = _normalise_date_column(prices, "prices")
    frame = _normalise_date_column(frame, frame_name)
    if _DATE_COLUMN not in prices.columns or _DATE_COLUMN not in frame.columns:
        if frame.height != prices.height:
            raise RowCountMismatchError(prices.height, frame.height, frame_name)
        return frame
    _check_date_order(prices, "prices")
    expected, actual = (_wall_clock(f[_DATE_COLUMN]).to_list() for f in (prices, frame))
    if actual == expected:
        return frame
    _check_known_dates(expected, actual, frame, frame_name)
    _check_date_order(frame, frame_name)
    row_of = {day: row for row, day in enumerate(actual)}
    rows = pl.Series([row_of.get(day) for day in expected], dtype=pl.UInt32)
    if carry_forward:
        rows = rows.forward_fill()
    return frame.select(pl.all().gather(rows)).with_columns(prices[_DATE_COLUMN])
