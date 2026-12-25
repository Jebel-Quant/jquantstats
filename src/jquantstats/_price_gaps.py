"""The policy for missing prices: short gaps may be filled, positions need a price."""

from __future__ import annotations

import polars as pl

from ._portfolio_dates import _asset_columns, _check_dates, _find_date_column, _normalise_date_column
from .exceptions import RowCountMismatchError, UnpricedPositionError


def _validate_max_gap(max_gap: int) -> None:
    """Require a whole number that is not negative.

    Args:
        max_gap: The longest gap to fill, in rows.

    Raises:
        TypeError: If *max_gap* is not an integer.
        ValueError: If *max_gap* is negative.
    """
    if isinstance(max_gap, bool) or not isinstance(max_gap, int):
        raise TypeError(f"max_gap must be an integer, got {type(max_gap).__name__}")  # noqa: TRY003
    if max_gap < 0:
        raise ValueError(f"max_gap must not be negative, got {max_gap}")  # noqa: TRY003


def _is_missing(values: pl.Series) -> pl.Series:
    """Return True for every null and NaN."""
    return values.cast(pl.Float64).fill_nan(None).is_null()


def _fill_short_gaps(prices: pl.DataFrame, assets: list[str], max_gap: int) -> pl.DataFrame:
    """Carry the last price over at most *max_gap* consecutive missing ones.

    A longer gap is left as it is, not filled in part. So are the rows before
    the first and after the last price of an asset.

    Args:
        prices: Price frame.
        assets: Names of the price columns.
        max_gap: The longest gap to fill, in rows.

    Returns:
        The frame with the same columns and types.
    """
    filled = []
    for asset in assets:
        price = prices[asset]
        missing = _is_missing(price)
        gaps = pl.DataFrame({"missing": missing, "run": missing.rle_id()})
        short = gaps.select(
            pl.col("missing") & (pl.len().over("run") <= max_gap) & (pl.col("run") != pl.col("run").last())
        ).to_series()
        last_price = price.set(missing, None).forward_fill()
        filled.append(price.zip_with(~short, last_price))
    return prices.with_columns(filled)


def _fill_portfolio_prices(prices: pl.DataFrame, max_gap: int) -> pl.DataFrame:
    """Validate *max_gap* and fill the short gaps of every asset.

    Args:
        prices: Price frame, with or without dates.
        max_gap: The longest gap to fill, in rows.

    Returns:
        The filled frame, or *prices* itself if *max_gap* is zero. Anything that
        is not a frame is returned too, as `Portfolio` reports it.
    """
    _validate_max_gap(max_gap)
    if max_gap == 0 or not isinstance(prices, pl.DataFrame):
        return prices
    return _fill_short_gaps(prices, _asset_columns(prices), max_gap)


def _row_label(frame: pl.DataFrame, row: int) -> object:
    """Return the date of *row*, or the row number without dates."""
    column = _find_date_column(frame)
    return f"row {row}" if column is None else frame[column][row]


def _check_positions_priced(prices: pl.DataFrame, positions: pl.DataFrame, frame_name: str) -> None:
    """Require a price wherever there is a position.

    A position that is zero or missing needs no price.

    Args:
        prices: Price frame.
        positions: Position frame with the same rows and assets.
        frame_name: Name of the position frame, used in the error.

    Raises:
        UnpricedPositionError: If there is a position on a day without a price.
    """
    for asset in _asset_columns(prices):
        position = positions[asset].cast(pl.Float64).fill_nan(None)
        unpriced = ((position != 0.0).fill_null(False) & _is_missing(prices[asset])).arg_true()
        if not unpriced.is_empty():
            row = unpriced[0]
            raise UnpricedPositionError(frame_name, asset, position[row], _row_label(prices, row))


def _check_submitted_positions(prices: pl.DataFrame, positions: pl.DataFrame, frame_name: str) -> None:
    """Check units or risk positions, before the missing price turns them into null.

    Args:
        prices: Price frame.
        positions: Position frame with the same assets.
        frame_name: Name of the position frame, used in the error.

    Raises:
        RowCountMismatchError: If the frames differ in length.
        DateMismatchError: If both frames have dates and these differ.
        UnpricedPositionError: If there is a position on a day without a price.
    """
    if positions.height != prices.height:
        raise RowCountMismatchError(prices.height, positions.height, frame_name)
    _check_dates(_normalise_date_column(prices, "prices"), _normalise_date_column(positions, frame_name), frame_name)
    _check_positions_priced(prices, positions, frame_name)


def _fill_empty_positions(prices: pl.DataFrame, positions: pl.DataFrame) -> pl.DataFrame:
    """Write empty positions as zero, which is what they count as in the profit.

    Without this, an average would skip the days on which nothing is held.

    Args:
        prices: Price frame.
        positions: Cash positions of a portfolio.

    Returns:
        The positions, zero where they were null or NaN, and null on days
        without a price.
    """
    filled = positions.with_columns(
        positions[asset].cast(pl.Float64).fill_nan(None).fill_null(0.0) for asset in _asset_columns(prices)
    )
    return _clear_unpriced_positions(prices, filled)


def _clear_unpriced_positions(prices: pl.DataFrame, positions: pl.DataFrame) -> pl.DataFrame:
    """Remove the positions on days without a price.

    Shifting or averaging positions moves them to such days, where nothing can
    be held. They have no effect on the profit.

    Args:
        prices: Price frame.
        positions: Cash positions that were derived from those of a portfolio.

    Returns:
        The positions, null on days without a price.
    """
    return positions.with_columns(
        positions[asset].set(_is_missing(prices[asset]), None) for asset in _asset_columns(prices)
    )
