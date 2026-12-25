"""The date axis of a portfolio: finding it, parsing it and checking it.

Portfolio pairs its frames row by row, so their dates have to agree. Positions
that skip dates are completed first, see `_portfolio_alignment`.
"""

from __future__ import annotations

import polars as pl

from ._utils._construction import _is_text, _parse_date_column, _reject_duplicate_dates, _text_to_dates
from .exceptions import DateMismatchError, UnsortedDatesError

# The canonical name of the date column throughout the Portfolio internals. Every
# _portfolio_* mixin tests for this exact name to decide whether it has a temporal
# axis, so inputs are normalised to it once at construction rather than each site
# having to cope with an arbitrary caller-chosen name.
_DATE_COLUMN = "date"


def _find_date_column(frame: pl.DataFrame) -> str | None:
    """Return the column of *frame* that holds its dates.

    Args:
        frame: A price or cash-position frame, with or without dates.

    Returns:
        ``'date'`` if there is such a column; otherwise the first temporal
        column, a column called ``'Date'`` in any capitalisation, or the first
        text column holding year-first dates, in that order. ``None`` if there
        is none.
    """
    if _DATE_COLUMN in frame.columns:
        return _DATE_COLUMN
    schema = frame.schema
    candidates = (
        *(name for name, dtype in schema.items() if dtype.is_temporal()),
        *(name for name in frame.columns if name.lower() == _DATE_COLUMN),
        *(name for name, dtype in schema.items() if _is_text(dtype) and _text_to_dates(frame[name]) is not None),
    )
    return candidates[0] if candidates else None


def _normalise_date_column(frame: pl.DataFrame, frame_name: str) -> pl.DataFrame:
    """Parse *frame*'s date column and rename it to ``'date'``.

    The Portfolio internals identify the date axis by name and type, so dates
    under any other label (``'Date'``, ``'timestamp'``, …) or stored as text
    would be treated as having no temporal axis at all — silently falling back
    to a positional index and a default ``periods_per_year``.  Normalising
    here makes that impossible.

    A frame whose ``'date'`` column is already temporal is returned untouched,
    so this is idempotent and cheap on the internal rebuild paths (`lag`,
    `truncate`, `smoothed_holding`) where the input is already canonical.

    Args:
        frame: A price or cash-position frame, with or without dates.
        frame_name: Descriptive name used in the error message.

    Returns:
        *frame* with its date column named ``'date'``, or *frame* unchanged
        when it has no dates.

    Raises:
        InvalidDateColumnError: If the date column holds text that is not in
            year-month-day order, or whole numbers that look like dates.
    """
    column = _find_date_column(frame)
    if column is None:
        return frame
    frame = _parse_date_column(frame, frame_name, column)
    dtype = frame.schema[column]
    if column == _DATE_COLUMN or not (dtype.is_temporal() or dtype.is_numeric()):
        return frame
    return frame.rename({column: _DATE_COLUMN})


def _asset_columns(frame: pl.DataFrame) -> list[str]:
    """Return the numeric columns of *frame* that are assets.

    A numeric date column holds row numbers, which are not an asset.

    Args:
        frame: A price or cash-position frame, with or without dates.

    Returns:
        The asset names in column order.
    """
    date_column = _find_date_column(frame)
    return [name for name, dtype in frame.schema.items() if dtype.is_numeric() and name != date_column]


def _wall_clock(dates: pl.Series) -> pl.Series:
    """Return *dates* as datetimes without a time zone, so that all date types compare.

    Args:
        dates: Dates of any type; one that is not temporal is returned unchanged.

    Returns:
        The dates in microseconds.
    """
    if not dates.dtype.is_temporal():
        return dates
    if isinstance(dates.dtype, pl.Datetime):
        dates = dates.dt.replace_time_zone(None)
    return dates.cast(pl.Datetime("us"))


def _check_date_order(frame: pl.DataFrame, frame_name: str) -> None:
    """Require unique, ascending dates. Missing dates do not count.

    Args:
        frame: Frame with a ``'date'`` column.
        frame_name: Descriptive name of the frame, used in the error.

    Raises:
        DuplicateDateError: If a date is repeated.
        UnsortedDatesError: If the dates are not in ascending order.
    """
    dated = frame.filter(pl.col(_DATE_COLUMN).is_not_null())
    _reject_duplicate_dates(dated, frame_name, _DATE_COLUMN)
    dates = dated[_DATE_COLUMN]
    descending = (dates < dates.shift(1)).fill_null(False).arg_true()
    if not descending.is_empty():
        raise UnsortedDatesError(dates[descending[0] - 1], dates[descending[0]], frame_name)


def _check_dates(prices: pl.DataFrame, frame: pl.DataFrame, frame_name: str) -> None:
    """Require unique, ascending dates that are the same in both frames.

    A frame without a ``'date'`` column is paired with the other by position,
    so there is nothing to compare.

    Args:
        prices: Price frame with a normalised date column, if any.
        frame: Frame of the same height that is paired with it row by row.
        frame_name: Descriptive name of that frame, used in the error.

    Raises:
        DuplicateDateError: If a date of *prices* is repeated; missing dates do not count.
        UnsortedDatesError: If the dates of *prices* are not in ascending order.
        DateMismatchError: If the dates differ in any row.
    """
    if _DATE_COLUMN not in prices.columns:
        return
    _check_date_order(prices, "prices")
    if _DATE_COLUMN not in frame.columns:
        return
    expected, actual = prices[_DATE_COLUMN], frame[_DATE_COLUMN]
    left, right = _wall_clock(expected).to_list(), _wall_clock(actual).to_list()
    for row, (a, b) in enumerate(zip(left, right, strict=True)):
        if a != b:
            raise DateMismatchError(frame_name, row, expected[row], actual[row])
