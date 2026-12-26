"""The check that returns can be compounded.

Compounding multiplies ``1 + r``. Below -100% that factor is negative, so the
running value changes sign and growth rates and drawdowns lose their meaning.
Every function that compounds returns calls `check_compoundable` first.
"""

from __future__ import annotations

from collections.abc import Iterable

import polars as pl

from .exceptions import ReturnBelowMinusOneError

# Room for rounding, so that a loss of exactly 100% is accepted.
_LOWEST = -1.0 - 1e-12


def check_compoundable(returns: pl.Series | pl.DataFrame, columns: Iterable[str] | None = None) -> None:
    """Reject returns below -100%.

    Args:
        returns: A return series, or a frame holding return columns.
        columns: The return columns of a frame. Defaults to all of them.

    Raises:
        ReturnBelowMinusOneError: If any return is below -100%.

    Examples:
        >>> check_compoundable(pl.Series("A", [0.1, -1.0]))
        >>> check_compoundable(pl.Series("A", [0.1, -1.5]))  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.ReturnBelowMinusOneError: ...
    """
    if isinstance(returns, pl.Series):
        returns = returns.to_frame()
    for name in returns.columns if columns is None else columns:
        lowest = returns[name].cast(pl.Float64).min()
        if isinstance(lowest, float) and lowest < _LOWEST:
            raise ReturnBelowMinusOneError(name, lowest)
