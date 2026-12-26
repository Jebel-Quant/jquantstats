"""Multi-factor regression of returns on a set of factor return series.

`greeks` regresses each asset on a single benchmark. This module generalises
that to several factors at once (market, size, value, momentum, or the caller's
own), estimated by ordinary least squares with an intercept, and reports the
alpha left over after them together with t-statistics and the fit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from .._periods import resolve_periods, returns_per_year
from ..exceptions import DuplicateDateError
from ._internals import _annualization_factor

if TYPE_CHECKING:
    from ..data import Data

# Prefix that keeps factor columns apart from asset columns of the same name
# while both live in one aligned frame.
_FACTOR_PREFIX = "__factor__"

# A sum of squares below this fraction of sum(y²) is rounding noise. For the
# residuals that means an exact fit, whose t-statistics would be meaningless;
# for the total it means a constant y, whose R² is undefined.
_EXACT_FIT = 1e-20


def _ols(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float] | None:
    """Fit ``y = [1, x] · b + e`` by least squares.

    Args:
        y: ``(n,)`` dependent variable.
        x: ``(n, k)`` regressors, without the intercept column.

    Returns:
        The ``(k + 1,)`` coefficients (intercept first), their t-statistics,
        R² and adjusted R²; ``None`` when there are no residual degrees of
        freedom or the design matrix is rank deficient. The fit statistics are
        NaN when ``y`` is constant, and the t-statistics are NaN when the fit
        is exact (residuals at rounding level).
    """
    n, k = x.shape
    design = np.column_stack([np.ones(n), x])
    dof = n - (k + 1)
    if dof <= 0 or np.linalg.matrix_rank(design) < k + 1:
        return None
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ coef
    rss = float(resid @ resid)
    tss = float(((y - y.mean()) ** 2).sum())
    if rss <= _EXACT_FIT * float(y @ y):
        t_stats = np.full(k + 1, np.nan)
    else:
        # With design = QR, inv(design' design) = R⁻¹ R⁻ᵀ, whose diagonal is the
        # row-wise sum of squares of R⁻¹. This avoids forming the normal equations.
        r_inv = np.linalg.solve(np.linalg.qr(design, mode="r"), np.eye(k + 1))
        t_stats = coef / np.sqrt(rss / dof * (r_inv**2).sum(axis=1))
    if tss <= _EXACT_FIT * float(y @ y):
        return coef, t_stats, float("nan"), float("nan")  # constant y: nothing to explain
    r2 = 1 - rss / tss
    return coef, t_stats, r2, 1 - (1 - r2) * (n - 1) / dof


def _factor_columns(factors: pl.DataFrame) -> tuple[str | None, list[str]]:
    """Find the date column and the factor columns of *factors*.

    Args:
        factors: Factor returns, one numeric column per factor, with at most
            one temporal column.

    Returns:
        The date column name (``None`` without one) and the factor names in
        order.

    Raises:
        ValueError: If *factors* has no numeric columns or several temporal
            ones.
    """
    temporal = [c for c, dtype in factors.schema.items() if dtype.is_temporal()]
    names = [c for c, dtype in factors.schema.items() if dtype.is_numeric()]
    if not names:
        raise ValueError("factors has no numeric factor columns")  # noqa: TRY003
    if len(temporal) > 1:
        raise ValueError(f"factors has several date columns, expected at most one: {temporal}")  # noqa: TRY003
    return (temporal[0] if temporal else None), names


class _FactorStatsMixin:
    """Mixin providing multi-factor regression."""

    _data: Data
    all: pl.DataFrame

    def _align_factors(self, factors: pl.DataFrame) -> tuple[pl.DataFrame, list[str]]:
        """Join *factors* to the returns, by date when both have one, else by position.

        Args:
            factors: Factor returns, one numeric column per factor, with at most
                one temporal column.

        Returns:
            The returns frame with the factor columns appended (renamed with a
            private prefix), and the original factor names in order.

        Raises:
            ValueError: If *factors* has no numeric columns or several temporal
                ones, if one side has dates and the other does not, or if
                positional alignment is needed and the heights differ.
            DuplicateDateError: If a date occurs more than once in *factors*.
        """
        factor_date, names = _factor_columns(factors)
        renamed = factors.select(pl.col(n).cast(pl.Float64).alias(_FACTOR_PREFIX + n) for n in names)

        index = self._data.index
        date_col = index.columns[0]
        data_has_dates = index[date_col].dtype.is_temporal()
        if factor_date is not None and data_has_dates:
            dates = factors[factor_date].cast(index[date_col].dtype).alias(date_col)
            repeated = dates.filter(dates.is_duplicated() & dates.is_not_null())
            if not repeated.is_empty():
                raise DuplicateDateError("factors", factor_date, repeated[0])
            keyed = renamed.with_columns(dates)
            return self.all.join(keyed, on=date_col, how="inner", maintain_order="left"), names
        if factor_date is not None or data_has_dates:
            side = "returns" if factor_date is None else "factors"
            raise ValueError(f"only the {side} have a date column, so they cannot be aligned by date")  # noqa: TRY003
        if factors.height != self.all.height:
            raise ValueError(  # noqa: TRY003
                f"without dates, factors must have one row per return: got {factors.height}, expected {self.all.height}"
            )
        return self.all.hstack(renamed), names

    def factor_regression(self, factors: pl.DataFrame, periods: int | float | None = None) -> pl.DataFrame:
        r"""Regress each return series on several factors at once.

        Fits, for every asset (and benchmark) column, the ordinary least squares
        model

        .. math::
            r_t = \alpha + \sum_j \beta_j f_{j,t} + \varepsilon_t

        Factors are aligned with the returns on the date column when both have
        one, or by position when neither does. Only rows where the asset and
        every factor are present and finite are used, so each asset may be
        fitted on a different number of observations (``n_obs``).

        With a single factor equal to the benchmark this reproduces `greeks`.

        Args:
            factors: Factor returns, one numeric column per factor, in the same
                units and frequency as the returns (e.g. Fama-French factors as
                decimals, not percent). At most one date column.
            periods: Periods per year used to annualise alpha. Defaults to the
                value inferred from the data.

        Returns:
            pl.DataFrame: One row per asset with ``asset``, ``n_obs``,
            ``alpha`` (annualised as intercept * periods, like `greeks`),
            ``alpha_tstat``, then ``beta_<factor>`` and ``tstat_<factor>`` for
            every factor, then ``r_squared`` and ``adj_r_squared``. All values
            are NaN for an asset with too few observations or collinear
            factors.

        Raises:
            ValueError: If *factors* cannot be aligned with the returns.
            DuplicateDateError: If a date occurs more than once in *factors*.

        Examples:
            >>> import polars as pl
            >>> from datetime import date, timedelta
            >>> from jquantstats import Data
            >>> dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(6)]
            >>> mkt = [0.01, -0.02, 0.015, 0.0, 0.005, -0.01]
            >>> smb = [0.002, 0.001, -0.003, 0.004, 0.0, 0.001]
            >>> fund = [0.0001 + 1.2 * m - 0.5 * s for m, s in zip(mkt, smb)]
            >>> data = Data.from_returns(returns=pl.DataFrame({"Date": dates, "fund": fund}))
            >>> factors = pl.DataFrame({"Date": dates, "mkt": mkt, "smb": smb})
            >>> result = data.stats.factor_regression(factors)
            >>> [round(result[c][0], 6) for c in ("beta_mkt", "beta_smb")]
            [1.2, -0.5]
        """
        aligned, names = self._align_factors(factors)
        factor_cols = [_FACTOR_PREFIX + n for n in names]

        rows: list[dict[str, object]] = []
        for asset, series in self._data.items():
            ppy = resolve_periods(periods, returns_per_year(self._data._periods_per_year, series))
            scale = _annualization_factor(ppy, sqrt=False)
            matrix = aligned.select([asset, *factor_cols]).to_numpy().astype(float)
            matrix = matrix[np.isfinite(matrix).all(axis=1)]
            row: dict[str, object] = {"asset": asset, "n_obs": matrix.shape[0]}
            fit = _ols(matrix[:, 0], matrix[:, 1:])
            if fit is None:
                coef = t_stats = np.full(len(names) + 1, np.nan)
                r2 = adj_r2 = float("nan")
            else:
                coef, t_stats, r2, adj_r2 = fit
            row["alpha"] = float(coef[0]) * scale
            row["alpha_tstat"] = float(t_stats[0])
            for j, name in enumerate(names, start=1):
                row[f"beta_{name}"] = float(coef[j])
                row[f"tstat_{name}"] = float(t_stats[j])
            row["r_squared"] = r2
            row["adj_r_squared"] = adj_r2
            rows.append(row)
        return pl.DataFrame(rows)
