"""Bring positions and weights, which may skip dates, to the rows of the prices."""

from __future__ import annotations

import polars as pl

from ._portfolio_dates import _DATE_COLUMN, _asset_columns, _check_date_order, _normalise_date_column, _wall_clock
from ._price_gaps import _check_positions_priced, _is_missing
from .exceptions import DateMismatchError, RowCountMismatchError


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
        carry_forward: Whether a date without a row repeats the row before it,
            for the assets that have a price on that date. Otherwise, and
            before the first row, the values are null. An empty value in a row
            of *frame* is kept as it is.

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
    known = {day for day in expected if day is not None}
    for row, day in enumerate(actual):
        if day not in known:
            raise DateMismatchError(frame_name, row, None, frame[_DATE_COLUMN][row])
    _check_date_order(frame, frame_name)
    row_of = {day: row for row, day in enumerate(actual)}
    rows = pl.Series([row_of.get(day) for day in expected], dtype=pl.UInt32)
    if not carry_forward:
        return frame.select(pl.all().gather(rows)).with_columns(prices[_DATE_COLUMN])
    aligned = frame.select(pl.all().gather(rows.forward_fill())).with_columns(prices[_DATE_COLUMN])
    return aligned.with_columns(
        pl.when(rows.is_null() & _is_missing(prices[asset])).then(None).otherwise(pl.col(asset)).alias(asset)
        for asset in _asset_columns(prices)
        if asset in aligned.columns
    )


def _align_submitted_positions(prices: pl.DataFrame, positions: pl.DataFrame, frame_name: str) -> pl.DataFrame:
    """Align and check units or risk positions, before the missing price turns them into null.

    Args:
        prices: Price frame.
        positions: Position frame with the same assets.
        frame_name: Name of the position frame, used in the error.

    Returns:
        The positions with the rows of *prices*, as from `_align_to_prices`.

    Raises:
        RowCountMismatchError: If a frame has no dates and the lengths differ.
        DateMismatchError: If there is a position on a date without prices.
        UnpricedPositionError: If there is a position on a day without a price.
    """
    positions = _align_to_prices(prices, positions, frame_name)
    _check_positions_priced(prices, positions, frame_name)
    return positions
