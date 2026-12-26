"""The check that prices and positions have the same assets."""

from __future__ import annotations

import polars as pl

from ._portfolio_dates import _find_date_column
from .exceptions import AssetMismatchError


def _check_assets(prices: pl.DataFrame, positions: pl.DataFrame, frame_name: str) -> None:
    """Require a numeric column in both frames for every asset.

    A column that is text in both frames, or text in one and absent in the
    other, is not an asset. A column without any value has no type, and fits
    both. Date columns are left out, as they may hold row numbers.

    Args:
        prices: Price frame.
        positions: Frame with one position column per asset.
        frame_name: Name of that frame, used in the error.

    Raises:
        AssetMismatchError: If an asset is missing or not numeric in one frame.
    """

    def split(frame: pl.DataFrame) -> tuple[list[str], set[str]]:
        """Return the numeric columns, and those that have no type."""
        date_column = _find_date_column(frame)
        schema = {name: dtype for name, dtype in frame.schema.items() if name != date_column}
        numeric = [name for name, dtype in schema.items() if dtype.is_numeric()]
        return numeric, {name for name, dtype in schema.items() if dtype == pl.Null}

    priced, unpriced = split(prices)
    held, unheld = split(positions)
    without_position = [name for name in priced if name not in unheld.union(held)]
    without_price = [name for name in held if name not in unpriced.union(priced)]
    if without_position or without_price:
        raise AssetMismatchError(frame_name, without_position, without_price)
