"""Domain-specific exception types for the jquantstats package.

This module defines a hierarchy of exceptions that provide meaningful context
when data-validation errors occur within the package.

All exceptions inherit from `JQuantStatsError` so callers can catch the
entire family with a single ``except JQuantStatsError`` clause if they prefer.
Most also inherit the builtin the condition would otherwise have raised --
`MissingDateColumnError` is a `ValueError` too -- so naming a condition here
never costs a caller the builtin contract.

Argument validation is deliberately *not* in this hierarchy
-----------------------------------------------------------

A few dozen raises across ``src/`` are plain `TypeError`, `ValueError` or
`AttributeError` rather than members of the taxonomy above, each carrying a
``# noqa: TRY003``. That is a standing exemption, not drift, and this paragraph
is the single place it is recorded.

The split is by *who made the mistake*. The taxonomy describes conditions in
the caller's **data** -- a frame with no date column, a benchmark that does not
overlap the returns -- which a caller may reasonably want to catch as a family
and recover from. The exempt raises describe a broken **call contract**: a
window that is not a positive integer, a cost that is not finite, an ``n`` that
is not an ``int``. Those signal a bug at the call site, and folding them into
`JQuantStatsError` would mean ``except JQuantStatsError`` silently swallowed
the caller's own programming errors alongside the data conditions it meant to
handle.

The suppression is needed because TRY003 wants the message moved inside the
exception class, which for a one-off argument check would mean declaring a
class per check. The repo already ignores ``EM`` repo-wide for the same reason
("literal exception messages are fine at our scale", ``ruff.toml``); TRY003 is
the same trade-off made one call at a time. The suppressions are not annotated
individually because the longest affected line is already 117 of the 120
columns ``ruff.toml`` allows, leaving no room for a pointer.

The exemption's scope is enforced rather than merely described:
``tests/test_jquantstats/test_exception_policy.py`` asserts that every
``# noqa: TRY003`` in ``src/`` sits on a raise of one of those three builtins,
so the suppression cannot quietly spread to the taxonomy or to any other rule.

Examples:
    >>> raise MissingDateColumnError("prices")  # doctest: +ELLIPSIS
    Traceback (most recent call last):
        ...
    jquantstats.exceptions.MissingDateColumnError: ...
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


def _restore(cls: type[JQuantStatsError], args: tuple[Any, ...], attributes: dict[str, Any]) -> JQuantStatsError:
    """Rebuild an error from its message and attributes, without calling its own constructor.

    Args:
        cls: Class of the error.
        args: The ``args`` of the error, which hold its finished message.
        attributes: The attributes that the constructor had set.

    Returns:
        An error equal to the original one.
    """
    error = cls.__new__(cls, *args)
    if isinstance(error, ImportError):
        # It keeps the message in a field of its own, which only its __init__ sets.
        ImportError.__init__(error, *args)
    error.__dict__.update(attributes)
    return error


class JQuantStatsError(Exception):
    """Base class for all JQuantStats domain errors.

    The errors can be pickled, so they reach the caller from a worker process.

    Examples:
        >>> import pickle
        >>> error = pickle.loads(pickle.dumps(NonPositiveAumError(-1.0)))
        >>> error.aum, str(error)
        (-1.0, 'aum must be strictly positive and finite, got -1.0.')
    """

    def __reduce__(self) -> tuple[Callable[..., JQuantStatsError], tuple[Any, ...]]:
        """Tell pickle and copy how to rebuild the error.

        By default they call the class with ``args``. That is the finished
        message here, while the constructors take the values it is made of.
        """
        return _restore, (type(self), self.args, self.__dict__.copy())


class MissingDateColumnError(JQuantStatsError, ValueError):
    """Raised when a required date column is absent from a DataFrame.

    Args:
        frame_name: Descriptive name of the frame missing the column (e.g. ``"prices"``).
        column: Name of the date column that was looked up (e.g. the
            ``date_col`` argument). When omitted, the column was being
            auto-detected rather than looked up by name.
        available: Column names actually present in the frame, included in
            the error message to help diagnose the mismatch. Supplying them
            without a *column* selects the auto-detection wording — no
            temporal column was found to use as the date axis.

    Examples:
        >>> raise MissingDateColumnError("prices")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.MissingDateColumnError: ...
    """

    def __init__(self, frame_name: str, column: str | None = None, available: list[str] | None = None) -> None:
        """Initialize with the frame name and, optionally, the missing column and available columns."""
        available = [] if available is None else list(available)
        cols = ", ".join(f"'{c}'" for c in available) if available else ""
        if column is None and not cols:
            msg = f"DataFrame '{frame_name}' is missing the required 'date' column."
        else:
            lookup = (
                f"has no column '{column}' to use as the date column"
                if column is not None
                else "has no temporal column to use as the date column"
            )
            msg = (
                f"DataFrame '{frame_name}' {lookup}"
                + (f"; available columns: {cols}" if cols else "")
                + ". Pass date_col=<name of an existing column>."
            )
        super().__init__(msg)
        self.frame_name = frame_name
        self.column = column
        self.available = available


class DatesRequiredError(MissingDateColumnError):
    """Raised when a method needs dates and the data has only row numbers.

    Subclasses `MissingDateColumnError`, which some of these methods raised
    before.

    Args:
        method: Name of the method that needs dates.

    Examples:
        >>> raise DatesRequiredError("monthly_returns")
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.DatesRequiredError: monthly_returns needs dates, but the data has none
    """

    def __init__(self, method: str) -> None:
        """Initialize with the name of the method that needs dates."""
        super().__init__(method)
        self.args = (f"{method} needs dates, but the data has none",)
        self.method = method


class InvalidDateColumnError(JQuantStatsError, ValueError):
    """Raised when a date column holds values that are not recognised as dates.

    Year-first text such as ``2023-12-31`` is parsed. Other text is rejected,
    because ``01/02/2023`` can be read in two ways, and so are whole numbers
    that look like dates, such as ``20231231``: used as row numbers, they would
    make every annualised statistic assume 252 periods per year.

    Args:
        frame_name: Descriptive name of the frame (e.g. ``"prices"``).
        column: Name of the date column.
        example: The first value of the column.

    Examples:
        >>> raise InvalidDateColumnError("prices", "date", 20231231)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.InvalidDateColumnError: ...
    """

    def __init__(self, frame_name: str, column: str, example: str | int) -> None:
        """Initialize with the frame, its date column and the first value."""
        if isinstance(example, int):
            problem = f"whole numbers that look like dates, such as {example}"
            fix = f"pl.col({column!r}).cast(pl.String).str.to_date('%Y%m%d')"
        else:
            problem = f"text that is not a year-month-day date, such as {example!r}"
            fix = f"pl.col({column!r}).str.to_date('%d/%m/%Y'), using the format of your dates"
        super().__init__(f"Column {column!r} of DataFrame {frame_name!r} holds {problem}. Convert it first: {fix}.")
        self.frame_name = frame_name
        self.column = column
        self.example = example


class InvalidCashPositionTypeError(JQuantStatsError, TypeError):
    """Raised when ``cashposition`` is not a `polars.DataFrame`.

    Args:
        actual_type: The ``type.__name__`` of the value that was supplied.

    Examples:
        >>> raise InvalidCashPositionTypeError("dict")
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.InvalidCashPositionTypeError: cashposition must be pl.DataFrame, got dict.
    """

    def __init__(self, actual_type: str) -> None:
        """Initialize with the offending type name."""
        super().__init__(f"cashposition must be pl.DataFrame, got {actual_type}.")
        self.actual_type = actual_type


class InvalidPricesTypeError(JQuantStatsError, TypeError):
    """Raised when ``prices`` is not a `polars.DataFrame`.

    Args:
        actual_type: The ``type.__name__`` of the value that was supplied.

    Examples:
        >>> raise InvalidPricesTypeError("list")
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.InvalidPricesTypeError: prices must be pl.DataFrame, got list.
    """

    def __init__(self, actual_type: str) -> None:
        """Initialize with the offending type name."""
        super().__init__(f"prices must be pl.DataFrame, got {actual_type}.")
        self.actual_type = actual_type


class NonPositiveAumError(JQuantStatsError, ValueError):
    """Raised when ``aum`` is not a finite, strictly positive number.

    Args:
        aum: The value that was supplied.

    Examples:
        >>> raise NonPositiveAumError(0.0)
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.NonPositiveAumError: aum must be strictly positive and finite, got 0.0.
    """

    def __init__(self, aum: float) -> None:
        """Initialize with the offending aum value."""
        super().__init__(f"aum must be strictly positive and finite, got {aum}.")
        self.aum = aum


class CapitalLostError(JQuantStatsError, ValueError):
    """Raised when statistics are requested for returns that use up the whole capital.

    Once the NAV reaches zero or below, growth rates, drawdowns and ratios
    have no meaning. The NAV itself stays available, so the loss can still be
    inspected with ``portfolio.nav_accumulated``.

    Args:
        when: The date, or the row number of an undated portfolio, at which
            the NAV first reaches zero or below.

    Examples:
        >>> raise CapitalLostError("2024-01-05")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.CapitalLostError: ...
    """

    def __init__(self, when: object) -> None:
        """Initialize with the date or row at which the capital was lost."""
        super().__init__(
            f"The portfolio loses its whole capital: the NAV is zero or below at {when}, so statistics are undefined. "
            "Check that aum matches the size of the positions; nav_accumulated shows the NAV."
        )
        self.when = when


class RowCountMismatchError(JQuantStatsError, ValueError):
    """Raised when ``prices`` and a frame aligned with it have different numbers of rows.

    Args:
        prices_rows: Number of rows in the prices DataFrame.
        cashposition_rows: Number of rows in the frame that should match it.
        frame_name: Name of that frame in the message; ``"cashposition"`` by
            default, ``"weights"`` or ``"realized_costs"`` where those are checked.

    Examples:
        >>> raise RowCountMismatchError(10, 9)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.RowCountMismatchError: ...
    """

    def __init__(self, prices_rows: int, cashposition_rows: int, frame_name: str = "cashposition") -> None:
        """Initialize with the row counts of the two mismatched DataFrames."""
        super().__init__(
            f"{frame_name} and prices must have the same number of rows, "
            f"got {frame_name}={cashposition_rows} and prices={prices_rows}."
        )
        self.prices_rows = prices_rows
        self.cashposition_rows = cashposition_rows


class DateMismatchError(JQuantStatsError, ValueError):
    """Raised when ``prices`` and a frame aligned with it have different dates.

    Args:
        frame_name: Name of the frame that should match the prices.
        row: The first row in which the dates differ.
        prices_date: The date of the prices in that row, or None if the dates
            may differ but the prices do not have *frame_date* at all.
        frame_date: The date of the other frame in that row.

    Examples:
        >>> raise DateMismatchError("cashposition", 0, "2024-01-01", "2025-01-01")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.DateMismatchError: ...
    """

    def __init__(self, frame_name: str, row: int, prices_date: object, frame_date: object) -> None:
        """Initialize with the frame and the first row in which the dates differ."""
        if prices_date is None:
            message = f"{frame_name} has the date {frame_date} in row {row}, which prices does not have."
        else:
            message = (
                f"{frame_name} and prices must have the same dates, "
                f"got {frame_name}={frame_date} and prices={prices_date} in row {row}."
            )
        super().__init__(message)
        self.frame_name = frame_name
        self.row = row


class UnsortedDatesError(JQuantStatsError, ValueError):
    """Raised when the dates of ``prices`` or positions do not run from old to new.

    Args:
        previous: The date before the one that is out of order.
        current: The date that is out of order.
        frame_name: Name of the frame with these dates.

    Examples:
        >>> raise UnsortedDatesError("2024-01-02", "2024-01-01")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.UnsortedDatesError: ...
    """

    def __init__(self, previous: object, current: object, frame_name: str = "prices") -> None:
        """Initialize with the two dates that are out of order."""
        super().__init__(
            f"The dates of {frame_name} must be in ascending order, got {current} after {previous}. "
            "Sort prices and positions by date first."
        )
        self.previous = previous
        self.current = current


class IntegerIndexBoundError(JQuantStatsError, TypeError):
    """Raised when a row-index bound is not an integer.

    Args:
        param: Name of the offending parameter (e.g. ``"start"`` or ``"end"``).
        actual_type: The ``type.__name__`` of the value that was supplied.

    Examples:
        >>> raise IntegerIndexBoundError("start", "str")
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.IntegerIndexBoundError: start must be an integer, got str.
    """

    def __init__(self, param: str, actual_type: str) -> None:
        """Initialize with the parameter name and the offending type."""
        super().__init__(f"{param} must be an integer, got {actual_type}.")
        self.param = param
        self.actual_type = actual_type


class InvalidTruncateBoundError(JQuantStatsError, ValueError):
    """Raised when a truncation bound is neither a row index nor a usable date.

    Covers a value of an unsupported type (a float, a bool) and a string that
    is not ISO-8601, both on an object that *has* a temporal index.  An
    integer-indexed object raises `IntegerIndexBoundError` instead, since there
    the only legal bound is a row index.

    Args:
        param: Name of the offending parameter (e.g. ``"start"`` or ``"end"``).
        value: The value that was supplied.

    Examples:
        >>> raise InvalidTruncateBoundError("start", "last tuesday")
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.InvalidTruncateBoundError: start must be an int row index, a date/datetime, \
or an ISO-8601 string; got 'last tuesday'.
    """

    def __init__(self, param: str, value: Any) -> None:
        """Initialize with the parameter name and the offending value."""
        super().__init__(f"{param} must be an int row index, a date/datetime, or an ISO-8601 string; got {value!r}.")
        self.param = param
        self.value = value


class MixedTruncateBoundsError(JQuantStatsError, TypeError):
    """Raised when ``start`` and ``end`` mix a row index with a date.

    The two describe different axes, so honouring one and ignoring the other
    would silently truncate to a range the caller never asked for.

    Args:
        row_param: Name of the parameter given as a row index.
        date_param: Name of the parameter given as a date.

    Examples:
        >>> raise MixedTruncateBoundsError("start", "end")
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.MixedTruncateBoundsError: start and end must both be row indices or both be \
dates; got start as a row index and end as a date.
    """

    def __init__(self, row_param: str, date_param: str) -> None:
        """Initialize with the row-index and date parameter names."""
        super().__init__(
            f"start and end must both be row indices or both be dates; "
            f"got {row_param} as a row index and {date_param} as a date."
        )
        self.row_param = row_param
        self.date_param = date_param


class PositionExprColumnError(JQuantStatsError, ValueError):
    """Raised when a position expression creates columns that do not exist in prices.

    Position expressions (``cash_position``, ``position``, ``risk_position``)
    are evaluated against the prices frame and must overwrite existing asset
    columns. An expression that creates a *new* column (e.g. via ``.alias``)
    leaves the original asset columns untouched, which would silently treat
    raw prices as positions.

    Args:
        param: Name of the offending parameter (e.g. ``"cash_position"``).
        extra: Column names created by the expression that are absent from prices.

    Examples:
        >>> raise PositionExprColumnError("cash_position", ["A2"])  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.PositionExprColumnError: ...
    """

    def __init__(self, param: str, extra: list[str]) -> None:
        """Initialize with the parameter name and the unexpected columns it created."""
        cols = ", ".join(f"'{c}'" for c in extra)
        super().__init__(
            f"{param} expression created new column(s) {cols} that do not exist in prices. "
            f"Expressions must overwrite existing asset columns (e.g. pl.col('A') * 2); "
            f"asset columns the expression does not overwrite keep their raw price values."
        )
        self.param = param
        self.extra = list(extra)


class AssetMismatchError(JQuantStatsError, ValueError):
    """Raised when prices and positions do not have the same assets.

    Args:
        frame_name: Name of the position frame.
        without_position: Assets with prices but without numeric positions.
        without_price: Assets with positions but without numeric prices.

    Examples:
        >>> raise AssetMismatchError("cashposition", ["B"], [])  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.AssetMismatchError: ...
    """

    def __init__(self, frame_name: str, without_position: list[str], without_price: list[str]) -> None:
        """Initialize with the assets that are missing on either side."""
        problems = [
            f"{frame} has no numeric column for {assets}"
            for frame, assets in ((frame_name, without_position), ("prices", without_price))
            if assets
        ]
        super().__init__(f"{frame_name} and prices must have the same assets, but {' and '.join(problems)}.")
        self.frame_name = frame_name
        self.without_position = without_position
        self.without_price = without_price


class WeightsColumnError(JQuantStatsError, ValueError):
    """Raised when a target-weights frame names assets that are not in prices.

    `Portfolio.from_weights` aligns weights to prices by column name. A weight
    column with no matching price column cannot be traded, and dropping it
    silently would leave its weight in cash without the caller noticing.

    Args:
        unknown: Weight column names that have no matching price column.

    Examples:
        >>> raise WeightsColumnError(["C"])  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.WeightsColumnError: ...
    """

    def __init__(self, unknown: list[str]) -> None:
        """Initialize with the weight columns that have no price column."""
        cols = ", ".join(f"'{c}'" for c in unknown)
        super().__init__(f"weights contain column(s) {cols} that do not exist in prices.")
        self.unknown = list(unknown)


class RebalancePriceError(JQuantStatsError, ValueError):
    """Raised when a held or targeted asset has an unusable price on a rebalancing row.

    A rebalancing trades every asset that is held or targeted at that row's
    price. If that is zero, negative or infinite, the trade cannot be valued, so
    the simulation stops rather than guess. `Portfolio.from_weights` ignores
    the weight of an asset whose price is missing, and keeps its units.

    Args:
        row: 0-based row index of the rebalancing.
        assets: Assets that are held or targeted but have no usable price.

    Examples:
        >>> raise RebalancePriceError(3, ["A"])  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.RebalancePriceError: ...
    """

    def __init__(self, row: int, assets: list[str]) -> None:
        """Initialize with the rebalancing row and the unpriced assets."""
        cols = ", ".join(f"'{c}'" for c in assets)
        super().__init__(
            f"cannot rebalance at row {row}: asset(s) {cols} are held or targeted "
            f"but have no finite, positive price on that row."
        )
        self.row = row
        self.assets = list(assets)


class NoAssetColumnsError(JQuantStatsError, ValueError):
    """Raised when a DataFrame contains no numeric asset columns to aggregate.

    Args:
        frame_name: Descriptive name of the frame without asset columns (e.g. ``"profits"``).

    Examples:
        >>> raise NoAssetColumnsError("profits")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.NoAssetColumnsError: ...
    """

    def __init__(self, frame_name: str) -> None:
        """Initialize with the name of the frame lacking asset columns."""
        super().__init__(
            f"DataFrame '{frame_name}' contains no numeric asset columns; "
            f"at least one numeric column besides 'date' is required."
        )
        self.frame_name = frame_name


class NegativeCostBpsError(JQuantStatsError, ValueError):
    """Raised when a trading cost in basis points is negative.

    Args:
        cost_bps: The negative cost value that was supplied.

    Examples:
        >>> raise NegativeCostBpsError(-1.0)
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.NegativeCostBpsError: cost_bps must be non-negative, got -1.0.
    """

    def __init__(self, cost_bps: float) -> None:
        """Initialize with the offending cost value."""
        super().__init__(f"cost_bps must be non-negative, got {cost_bps}.")
        self.cost_bps = cost_bps


class NegativeAnnualFeeError(JQuantStatsError, ValueError):
    """Raised when an annual management fee is negative.

    Args:
        annual_fee: The negative fee value that was supplied.

    Examples:
        >>> raise NegativeAnnualFeeError(-0.01)
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.NegativeAnnualFeeError: annual_fee must be non-negative, got -0.01.
    """

    def __init__(self, annual_fee: float) -> None:
        """Initialize with the offending fee value."""
        super().__init__(f"annual_fee must be non-negative, got {annual_fee}.")
        self.annual_fee = annual_fee


class InvalidMaxBpsError(JQuantStatsError, ValueError):
    """Raised when ``max_bps`` is not a positive integer.

    Args:
        max_bps: The invalid value that was supplied.

    Examples:
        >>> raise InvalidMaxBpsError(0)
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.InvalidMaxBpsError: max_bps must be a positive integer, got 0.
    """

    def __init__(self, max_bps: Any) -> None:
        """Initialize with the offending value."""
        super().__init__(f"max_bps must be a positive integer, got {max_bps!r}.")
        self.max_bps = max_bps


class UncleanSeriesError(JQuantStatsError, ValueError):
    """Raised when a derived series contains null or non-finite values.

    Args:
        name: Name of the offending series (may be empty when unknown).
        reason: Either ``"null"`` or ``"non-finite"``.

    Examples:
        >>> raise UncleanSeriesError("profit", "null")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.UncleanSeriesError: ...
    """

    def __init__(self, name: str, reason: str) -> None:
        """Initialize with the series name and the kind of dirty value found."""
        label = f"series '{name}'" if name else "series"
        super().__init__(
            f"{label} contains {reason} values; inputs must produce a clean, finite series. "
            f"Check prices and positions for gaps or zero/negative prices."
        )
        self.name = name
        self.reason = reason


class UnpricedAssetError(JQuantStatsError, ValueError):
    """Raised when the P&L of an asset cannot be computed because of its price.

    Args:
        asset: Name of the asset.
        price: The unusable price: ``None`` if it is missing, else zero or infinite.
        when: The date of that price, or its row number without dates.

    Examples:
        >>> raise UnpricedAssetError("A", None, "2024-01-03")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.UnpricedAssetError: ...
    """

    def __init__(self, asset: str, price: float | None, when: object) -> None:
        """Initialize with the asset, its unusable price and the date."""
        problem = "no price" if price is None else f"a price of {price}"
        super().__init__(
            f"Asset {asset!r} has {problem} at {when}, but the portfolio holds this asset, so its profit is "
            "undefined. Correct the price at its source, or drop this date from prices and positions. To carry the "
            "last price over short gaps, pass max_gap to the from_... constructor."
        )
        self.asset = asset
        self.price = price
        self.when = when


class InfinitePositionError(JQuantStatsError, ValueError):
    """Raised when a position is infinite, so that its P&L is undefined.

    Args:
        asset: Name of the asset.
        when: The date of the position, or its row number without dates.

    Examples:
        >>> raise InfinitePositionError("A", "2024-01-03")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.InfinitePositionError: ...
    """

    def __init__(self, asset: str, when: object) -> None:
        """Initialize with the asset and the date."""
        super().__init__(
            f"The position in {asset!r} is infinite at {when}. In from_risk_position this happens when the price does "
            "not move, because its volatility is zero; vol_cap sets a lower bound."
        )
        self.asset = asset
        self.when = when


class MissingReturnsColumnError(JQuantStatsError, ValueError):
    """Raised when a frame handed to the returns bridge has no ``'returns'`` column.

    `jquantstats.portfolio.Portfolio.as_data` reads the return series from the
    ``'returns'`` column and ignores every other column.  A frame without one
    carries no return series at all, so it is rejected rather than silently
    analysed on whatever columns happen to be present.

    Args:
        available: Column names actually present in the frame, included in the
            error message to help diagnose the mismatch.

    Examples:
        >>> raise MissingReturnsColumnError(["date", "profit"])  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.MissingReturnsColumnError: ...
    """

    def __init__(self, available: list[str] | None = None) -> None:
        """Initialize with the column names present in the offending frame."""
        available = [] if available is None else list(available)
        cols = ", ".join(f"'{c}'" for c in available) if available else ""
        super().__init__(
            "DataFrame has no 'returns' column to bridge into Data"
            + (f"; available columns: {cols}" if cols else "")
            + ". Pass a frame produced by Portfolio.returns, cost_adjusted_returns "
            "or deduct_management_fee, or rename your return column to 'returns'."
        )
        self.available = available


class MuSchemaError(JQuantStatsError, ValueError):
    """Raised when a ``mu`` (expected-returns) frame doesn't match the portfolio's assets.

    Args:
        missing: Portfolio asset columns absent from the mu frame.

    Examples:
        >>> raise MuSchemaError(["AAPL"])  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.MuSchemaError: ...
    """

    def __init__(self, missing: list[str]) -> None:
        """Initialize with the asset columns missing from the mu frame."""
        cols = ", ".join(f"'{c}'" for c in missing)
        super().__init__(f"mu is missing expected-return columns for portfolio asset(s): {cols}.")
        self.missing = missing


class UnusablePriceError(JQuantStatsError, ValueError):
    """Raised when a price of zero or infinity leaves the next return undefined.

    Args:
        frame_name: Name of the price frame, ``"prices"`` or ``"benchmark"``.
        asset: Name of the asset.
        price: The price.
        when: The date of that price.

    Examples:
        >>> raise UnusablePriceError("prices", "A", 0.0, "2024-01-03")
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.UnusablePriceError: Asset 'A' in 'prices' has a price of 0.0 at 2024-01-03, ...
    """

    def __init__(self, frame_name: str, asset: str, price: float, when: object) -> None:
        """Initialize with the frame, the asset, its price and the date."""
        super().__init__(
            f"Asset {asset!r} in {frame_name!r} has a price of {price} at {when}, so its returns are undefined. "
            "If the price is really missing, replace it with null and pass null_strategy."
        )
        self.frame_name = frame_name
        self.asset = asset
        self.price = price
        self.when = when


class NullsInReturnsError(JQuantStatsError, ValueError):
    """Raised when null values are detected in returns (or benchmark) data.

    This happens with ``null_strategy="raise"`` only.  By default nulls stay in
    the data, and the statistics skip them.

    Use the ``null_strategy`` parameter on `from_returns`
    or `from_prices` to handle nulls automatically, or
    clean the data before construction.

    Args:
        frame_name: Descriptive name of the frame that contains nulls
            (e.g. ``"returns"`` or ``"benchmark"``).
        columns: Names of the columns that contain at least one null.
        prices: Whether the frame holds prices, for which the message suggests
            ``max_gap``.

    Examples:
        >>> raise NullsInReturnsError("returns", ["Asset1", "Asset2"])
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.NullsInReturnsError: ...
    """

    def __init__(self, frame_name: str, columns: list[str], *, prices: bool = False) -> None:
        """Initialize with the frame name and the columns that contain nulls."""
        filling = "a larger max_gap" if prices else "null_strategy='forward_fill'"
        cols_str = ", ".join(f"'{c}'" for c in columns)
        super().__init__(
            f"DataFrame '{frame_name}' contains null values in column(s): {cols_str}. "
            f"Pass null_strategy='drop' or {filling} to handle nulls "
            f"automatically, or clean the data before construction."
        )
        self.frame_name = frame_name
        self.columns = columns


class NonNumericColumnError(JQuantStatsError, TypeError):
    """Raised when a column that should hold returns or prices is not numeric.

    Args:
        frame_name: Descriptive name of the frame (e.g. ``"returns"``).
        column: Name of the column.
        dtype: Type of the column.

    Examples:
        >>> raise NonNumericColumnError("returns", "label", "String")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.NonNumericColumnError: ...
    """

    def __init__(self, frame_name: str, column: str, dtype: object) -> None:
        """Initialize with the frame, the column and its type."""
        super().__init__(
            f"Column '{column}' of '{frame_name}' has the type {dtype}, but every column except the dates "
            f"must be numeric. Remove it with {frame_name}.drop('{column}'), or cast it to a number."
        )
        self.frame_name = frame_name
        self.column = column
        self.dtype = dtype


class MissingRiskFreeRateError(JQuantStatsError, ValueError):
    """Raised when a risk-free rate series does not cover every return.

    Args:
        when: The first date without a rate.
        count: Number of dates without a rate.

    Examples:
        >>> raise MissingRiskFreeRateError("2024-01-03", 2)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.MissingRiskFreeRateError: ...
    """

    def __init__(self, when: object, count: int) -> None:
        """Initialize with the first date and the number of dates."""
        super().__init__(
            f"'rf' has no rate for {count} date(s) of the returns, the first one is {when}. Pass a rate for "
            "every date, or a single number."
        )
        self.when = when
        self.count = count


class DuplicateDateError(JQuantStatsError, ValueError):
    """Raised when a date occurs more than once in a frame.

    Args:
        frame_name: Descriptive name of the frame (e.g. ``"returns"``).
        column: Name of the date column.
        value: The first date that is repeated.

    Examples:
        >>> raise DuplicateDateError("returns", "date", "2024-01-02")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.DuplicateDateError: ...
    """

    def __init__(self, frame_name: str, column: str, value: object) -> None:
        """Initialize with the frame, its date column and the repeated date."""
        super().__init__(
            f"Column {column!r} of DataFrame {frame_name!r} contains {value} more than once. Each date must be unique."
        )
        self.frame_name = frame_name
        self.column = column
        self.value = value


class TimeZoneMismatchError(JQuantStatsError, ValueError):
    """Raised when only one of two frames has datetimes with a time zone.

    Without knowing the time zone of the other frame, it is unclear which
    datetimes are the same.

    Args:
        frame_name: Name of the frame that is aligned (e.g. ``"benchmark"``).
        time_zone: Its time zone, or None if it has none.
        reference_name: Name of the frame it is aligned with (e.g. ``"returns"``).
        reference_time_zone: The time zone of that frame, or None if it has none.

    Examples:
        >>> raise TimeZoneMismatchError("benchmark", "UTC", "returns", None)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.TimeZoneMismatchError: ...
    """

    def __init__(
        self, frame_name: str, time_zone: str | None, reference_name: str, reference_time_zone: str | None
    ) -> None:
        """Initialize with both frames and their time zones."""
        aware, naive = (frame_name, reference_name) if time_zone is not None else (reference_name, frame_name)
        super().__init__(
            f"The dates of {aware!r} have the time zone {time_zone or reference_time_zone}, those of {naive!r} have "
            f"none, so they cannot be matched. Remove it from {aware!r} with .dt.replace_time_zone(None), "
            f"or set the time zone of {naive!r} in the same way."
        )
        self.frame_name = frame_name
        self.time_zone = time_zone
        self.reference_name = reference_name
        self.reference_time_zone = reference_time_zone


class NoBenchmarkError(JQuantStatsError, AttributeError):
    """Raised when a benchmark-dependent statistic is requested without a benchmark.

    Subclasses `AttributeError` so existing callers that catch
    ``AttributeError`` for the no-benchmark path keep working unchanged.

    Examples:
        >>> raise NoBenchmarkError()
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.NoBenchmarkError: No benchmark data available
    """

    def __init__(self) -> None:
        """Initialize with the fixed no-benchmark message."""
        super().__init__("No benchmark data available")


class NonPositiveWindowError(JQuantStatsError, ValueError):
    """Raised when a rolling-window size is not a positive integer.

    Args:
        param: Name of the offending parameter (e.g. ``"window"`` or
            ``"rolling_period"``).

    Examples:
        >>> raise NonPositiveWindowError("window")
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.NonPositiveWindowError: window must be a positive integer
    """

    def __init__(self, param: str) -> None:
        """Initialize with the name of the offending window parameter."""
        super().__init__(f"{param} must be a positive integer")
        self.param = param


class NonPositivePeriodsPerYearError(JQuantStatsError, ValueError):
    """Raised when ``periods_per_year`` is not strictly positive.

    Examples:
        >>> raise NonPositivePeriodsPerYearError()
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.NonPositivePeriodsPerYearError: periods_per_year must be positive
    """

    def __init__(self) -> None:
        """Initialize with the fixed non-positive periods-per-year message."""
        super().__init__("periods_per_year must be positive")


class BenchmarkAlignmentWarning(UserWarning):
    """Emitted when aligning returns and benchmark drops rows from either side.

    Returns and benchmark are aligned on their common dates with an inner
    join.  Rows whose date appears in only one of the two frames are
    silently discarded by that join; this warning surfaces how many rows
    were lost so a partially overlapping benchmark cannot truncate the
    analysis unnoticed.

    Suppress it once the overlap is understood::

        import warnings
        from jquantstats.exceptions import BenchmarkAlignmentWarning

        warnings.filterwarnings("ignore", category=BenchmarkAlignmentWarning)
    """


class UnknownPlotBackendError(JQuantStatsError, ValueError):
    """Raised when an unrecognised plotting backend is selected.

    Args:
        backend: The rejected backend name.
        supported: The backend names that are accepted, in display order.

    Examples:
        >>> raise UnknownPlotBackendError("ggplot", ["matplotlib", "plotly"])
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.UnknownPlotBackendError: unknown plot backend 'ggplot'; ...
    """

    def __init__(self, backend: str, supported: list[str]) -> None:
        """Initialize with the rejected backend and the accepted alternatives."""
        expected = ", ".join(repr(name) for name in supported)
        super().__init__(f"unknown plot backend {backend!r}; expected one of {expected}")
        self.backend = backend
        self.supported = supported


class ReturnBelowMinusOneError(JQuantStatsError, ValueError):
    """Raised when returns below -100% would have to be compounded.

    Statistics that do not compound, such as the mean or the volatility, stay
    available.

    Args:
        column: Name of the return column.
        value: Its lowest return.

    Examples:
        >>> raise ReturnBelowMinusOneError("A", -1.5)  # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.ReturnBelowMinusOneError: ...
    """

    def __init__(self, column: str, value: float) -> None:
        """Initialize with the return column and its lowest return."""
        super().__init__(
            f"Column {column!r} has a return of {value:.2%} (after any risk-free rate). Returns below -100% cannot be "
            "compounded, so growth rates and drawdowns are undefined."
        )
        self.column = column
        self.value = value


class MissingBackendError(JQuantStatsError, ImportError):
    """Raised when a plotting backend is selected but its library is not installed.

    Subclasses `ImportError` as well as `JQuantStatsError` so that callers
    already guarding optional rendering with ``except ImportError`` keep
    working unchanged.

    Args:
        backend: The backend that could not be loaded.
        extra: The packaging extra that installs it.

    Examples:
        >>> raise MissingBackendError("matplotlib", "mpl")
        Traceback (most recent call last):
            ...
        jquantstats.exceptions.MissingBackendError: the 'matplotlib' plot backend requires matplotlib...
    """

    def __init__(self, backend: str, extra: str) -> None:
        """Initialize with the unavailable backend and the extra that provides it."""
        super().__init__(
            f"the {backend!r} plot backend requires {backend}, which is not installed. "
            f"Install it with: pip install 'jquantstats[{extra}]'"
        )
        self.backend = backend
        self.extra = extra
