"""Core descriptive, return, volatility and risk statistics.

The `BasicCoreMixin` here holds the leaf statistics that the composite
ratios in `_basic` build on, plus the shared static helpers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import polars as pl
from scipy.stats import norm

from .._compounding import check_compoundable
from .._periods import require_fraction, resolve_periods, returns_per_year
from ._core import columnwise_stat, drawdown_series, series_mean
from ._internals import annualization_factor, compounded_return, track_record

if TYPE_CHECKING:
    from ..data import Data

# ── Basic statistics mixin ───────────────────────────────────────────────────


class BasicCoreMixin:
    """Mixin providing basic return/risk and win/loss financial statistics.

    Covers: basic statistics (skew, kurtosis, avg return/win/loss), volatility,
    win/loss metrics (payoff ratio, profit factor), and risk metrics (VaR, CVaR,
    win rate, kelly criterion, best/worst, exposure).
    """

    _data: Data
    all: pl.DataFrame

    if TYPE_CHECKING:
        from .._protocol import DataLike

        data: DataLike

    @staticmethod
    def _positive(series: pl.Series) -> pl.Series:
        """Return only the positive values in *series*."""
        return series.filter(series > 0)

    @staticmethod
    def _negative(series: pl.Series) -> pl.Series:
        """Return only the negative values in *series*."""
        return series.filter(series < 0)

    @staticmethod
    def _mean_positive_expr(series: pl.Series) -> float:
        """Return the mean of all positive values in *series*, or NaN if none exist."""
        return series_mean(BasicCoreMixin._positive(series))

    @staticmethod
    def _mean_negative_expr(series: pl.Series) -> float:
        """Return the mean of all negative values in *series*, or NaN if none exist."""
        return series_mean(BasicCoreMixin._negative(series))

    @staticmethod
    def _gaussian_quantile(alpha: float, mu: float, sigma: float) -> float:
        """Gaussian inverse-CDF (``norm.ppf``) returning NaN for a zero-scale input.

        ``norm.ppf(alpha, mu, 0.0)`` already returns ``nan`` for a degenerate
        (zero-variance) distribution — but it emits an ``invalid value
        encountered in multiply`` RuntimeWarning while doing so (``inf * 0``
        internally).  Degenerate scale arises for a single observation (undefined
        std) or a constant series.  Short-circuiting to ``float("nan")`` keeps the
        exact same result while suppressing the spurious warning; downstream
        masking relies on this NaN (Polars treats ``x < nan`` as ``True``).
        """
        return float("nan") if sigma == 0.0 else float(norm.ppf(alpha, mu, sigma))

    # ── Basic statistics ──────────────────────────────────────────────────────

    @columnwise_stat
    def skew(self, series: pl.Series) -> int | float | None:
        """Calculate skewness (asymmetry) for each numeric column.

        Args:
            series (pl.Series): The series to calculate skewness for.

        Returns:
            float: The skewness value.

        """
        return series.skew(bias=False)

    @columnwise_stat
    def kurtosis(self, series: pl.Series) -> int | float | None:
        """Calculate the kurtosis of returns.

        The degree to which a distribution peak compared to a normal distribution.

        Args:
            series (pl.Series): The series to calculate kurtosis for.

        Returns:
            float: The kurtosis value.

        """
        return series.kurtosis(bias=False)

    @columnwise_stat
    def avg_return(self, series: pl.Series) -> float:
        """Calculate average return per non-zero value.

        Args:
            series (pl.Series): The series to calculate average return for.

        Returns:
            float: The average return value.

        """
        return series_mean(series.filter(series.is_not_null() & (series != 0)))

    @columnwise_stat
    def avg_win(self, series: pl.Series) -> float:
        """Calculate the average winning return/trade for an asset.

        Args:
            series (pl.Series): The series to calculate average win for.

        Returns:
            float: The average winning return.

        """
        return self._mean_positive_expr(series)

    @columnwise_stat
    def avg_loss(self, series: pl.Series) -> float:
        """Calculate the average loss return/trade for a period.

        Args:
            series (pl.Series): The series to calculate average loss for.

        Returns:
            float: The average loss return.

        """
        return self._mean_negative_expr(series)

    @columnwise_stat
    def comp(self, series: pl.Series) -> float:
        """Calculate the total compounded return over the full period.

        Computed as product(1 + r) - 1.

        Args:
            series (pl.Series): The series to calculate compounded return for.

        Returns:
            float: Total compounded return.

        """
        return compounded_return(series)

    @columnwise_stat
    def geometric_mean(self, series: pl.Series, periods: int | float | None = None, annualize: bool = False) -> float:
        """Calculate the geometric mean of returns.

        Computed as the per-period geometric average: (∏(1 + rᵢ))^(1/n) - 1.
        When annualized, raises to the power of periods_per_year instead of 1/n.

        Args:
            series (pl.Series): The series to calculate geometric mean for.
            periods (int | float, optional): Periods per year for annualization. Defaults to periods_per_year.
            annualize (bool): Whether to annualize the result. Defaults to False.

        Returns:
            float: The geometric mean return.


        Returns NaN when:
            ``float("nan")`` when the series has no non-null observations or the
            compounded return ``product(1 + r)`` is non-positive.
        """
        raw_periods = resolve_periods(periods, returns_per_year(self._data._periods_per_year, series))
        clean = series.drop_nulls().cast(pl.Float64)
        n = clean.len()
        if n == 0:
            return float("nan")  # indeterminate: no observations
        check_compoundable(clean)
        compound = float((1.0 + clean).product())
        if compound <= 0:
            return float("nan")  # indeterminate: non-positive compound return
        exponent = raw_periods / n if annualize else (1.0 / n)
        return float(compound**exponent) - 1.0

    # ── Volatility & risk ─────────────────────────────────────────────────────

    @columnwise_stat
    def volatility(self, series: pl.Series, periods: int | float | None = None, annualize: bool = True) -> float:
        """Calculate the volatility of returns.

        - Std dev of returns
        - Annualized by sqrt(periods) if `annualize` is True.

        Args:
            series (pl.Series): The series to calculate volatility for.
            periods (int, optional): Number of periods per year. Defaults to
                None, which infers the number from the data.
            annualize (bool, optional): Whether to annualize the result. Defaults to True.

        Returns:
            float: The volatility value.

        """
        raw_periods = resolve_periods(periods, returns_per_year(self._data._periods_per_year, series))

        factor = annualization_factor(raw_periods) if annualize else 1.0
        std_val = cast(float, series.std())
        return (std_val if std_val is not None else 0.0) * factor

    @columnwise_stat
    def mad(self, series: pl.Series, periods: int | float | None = None, annualize: bool = True) -> float:
        """Calculate the Mean Absolute Deviation (MAD) of returns.

        MAD is the mean of absolute deviations from the mean return:
        mean(|r - mean(r)|). It is a robust measure of dispersion less
        sensitive to outliers than standard deviation.

        - Annualized by sqrt(periods) if `annualize` is True.

        Args:
            series (pl.Series): The series to calculate MAD for.
            periods (int, optional): Number of periods per year. Defaults to periods_per_year.
            annualize (bool, optional): Whether to annualize the result. Defaults to True.

        Returns:
            float: The MAD value.
        """
        raw_periods = resolve_periods(periods, returns_per_year(self._data._periods_per_year, series))

        factor = annualization_factor(raw_periods) if annualize else 1.0
        mean_val = series_mean(series)
        mad_val = cast(float, (series - mean_val).abs().mean())
        return (mad_val if mad_val is not None else 0.0) * factor

    # ── Win / loss metrics ────────────────────────────────────────────────────

    @columnwise_stat
    def payoff_ratio(self, series: pl.Series) -> float:
        """Measure the payoff ratio.

        The payoff ratio is calculated as average win / abs(average loss).

        Args:
            series (pl.Series): The series to calculate payoff ratio for.

        Returns:
            float: The payoff ratio value.

        """
        avg_win = self._mean_positive_expr(series)
        avg_loss = float(np.abs(self._mean_negative_expr(series)))
        return avg_win / avg_loss

    @columnwise_stat
    def profit_ratio(self, series: pl.Series) -> float:
        """Measure the profit ratio.

        The profit ratio is calculated as win ratio / loss ratio.

        Args:
            series (pl.Series): The series to calculate profit ratio for.

        Returns:
            float: The profit ratio value.


        Returns NaN when:
            ``float("nan")`` when the series has no wins or no losses.
        """
        wins = series.filter(series >= 0)
        losses = self._negative(series)

        # Filtering can legitimately leave no wins or no losses for one-sided return series.
        if wins.is_empty() or losses.is_empty():
            return float("nan")  # indeterminate: no wins or no losses

        win_mean = series_mean(wins)
        loss_mean = series_mean(losses)
        win_ratio = float(np.abs(win_mean / wins.count()))
        loss_ratio = float(np.abs(loss_mean / losses.count()))

        return win_ratio / loss_ratio

    @columnwise_stat
    def profit_factor(self, series: pl.Series) -> float:
        """Measure the profit factor.

        The profit factor is calculated as wins / loss.

        Args:
            series (pl.Series): The series to calculate profit factor for.

        Returns:
            float: The profit factor value. ``float("inf")`` when there are
                gains but no losses.


        Returns NaN when:
            ``float("nan")`` when there are neither gains nor losses.
        """
        wins_sum = float(self._positive(series).sum())
        losses_sum = float(self._negative(series).sum())
        if losses_sum == 0.0:
            return float("inf") if wins_sum > 0.0 else float("nan")

        return abs(wins_sum / losses_sum)

    # ── Risk metrics ──────────────────────────────────────────────────────────

    @columnwise_stat
    def value_at_risk(self, series: pl.Series, sigma: float = 1.0, alpha: float = 0.05) -> float:
        """Calculate the daily value-at-risk.

        Uses variance-covariance calculation with confidence level.

        Args:
            series (pl.Series): The series to calculate value at risk for.
            alpha (float, optional): Confidence level. Defaults to 0.05.
            sigma (float, optional): Standard deviation multiplier. Defaults to 1.0.

        Returns:
            float: The value at risk.

        """
        require_fraction("alpha", alpha)
        mean_val = series_mean(series)
        std_val = cast(float, series.std())
        mu = mean_val
        sigma *= std_val if std_val is not None else 0.0

        return self._gaussian_quantile(alpha, mu, sigma)

    @staticmethod
    def _gaussian_expected_shortfall(alpha: float, mu: float, sigma: float) -> float:
        """Closed-form expected shortfall ``E[X | X <= VaR_alpha]`` of ``N(mu, sigma)``.

        This is the estimator that belongs with `value_at_risk`'s
        variance-covariance method. A degenerate (zero-scale) distribution has
        no tail beyond its single point, so the shortfall is ``mu`` itself.
        """
        if sigma == 0.0:
            return mu
        return float(mu - sigma * norm.pdf(norm.ppf(alpha)) / alpha)

    @columnwise_stat
    def _conditional_value_at_risk_impl(
        self, series: pl.Series, sigma: float = 1.0, alpha: float = 0.05, method: str = "parametric"
    ) -> float:
        """Inner per-series implementation of conditional value-at-risk."""
        series = series.drop_nulls().drop_nans()
        if series.is_empty():
            return float("nan")
        if method == "historical":
            threshold = cast(float, series.quantile(alpha, interpolation="linear"))
            return series_mean(series.filter(series <= threshold))
        std_val = cast(float | None, series.std())
        if std_val is None:
            return float("nan")  # indeterminate: a single observation has no spread
        return self._gaussian_expected_shortfall(alpha, series_mean(series), sigma * std_val)

    def conditional_value_at_risk(
        self,
        sigma: float = 1.0,
        confidence: float | None = None,
        alpha: float | None = None,
        method: str = "parametric",
    ) -> dict[str, float]:
        """Calculate the conditional value-at-risk (CVaR / Expected Shortfall).

        Also known as CVaR or expected shortfall, calculated for each numeric column.

        The tail can be specified either way round: ``confidence`` matches the
        QuantStats spelling, ``alpha`` matches `value_at_risk` on this same
        object. They are two names for one quantity (``alpha = 1 - confidence``),
        so passing both is an error rather than a silent preference.

        Args:
            sigma (float, optional): Standard deviation multiplier. Defaults to 1.0.
            confidence (float, optional): Confidence level (e.g. 0.95 for 95 %).
                Converted internally to ``alpha = 1 - confidence``. Mutually
                exclusive with ``alpha``.
            alpha (float, optional): Tail probability in the *loss* tail (e.g. 0.05
                for 95 % confidence). Mutually exclusive with ``confidence``.
                Both defaulting to ``None`` selects ``alpha = 0.05``.
            method (str, optional): ``"parametric"`` (default) is the closed-form
                normal expected shortfall, consistent with `value_at_risk`.
                ``"historical"`` averages the observations at or below the
                empirical ``alpha`` quantile, which captures fat tails but needs
                enough data to be meaningful.

        Returns:
            dict[str, float]: The conditional value at risk per asset column.

        Raises:
            ValueError: If both ``confidence`` and ``alpha`` are given, or
                ``method`` is not ``"parametric"`` or ``"historical"``.

        """
        if method not in ("parametric", "historical"):
            raise ValueError(f"method must be 'parametric' or 'historical', got {method!r}")  # noqa: TRY003
        if confidence is not None and alpha is not None:
            raise ValueError(  # noqa: TRY003
                f"Pass either confidence or alpha, not both "
                f"(got confidence={confidence!r}, alpha={alpha!r}); alpha = 1 - confidence"
            )
        if confidence is not None:
            require_fraction("confidence", confidence)
            alpha = 1.0 - confidence
        elif alpha is None:
            alpha = 0.05
        require_fraction("alpha", alpha)

        return self._conditional_value_at_risk_impl(sigma=sigma, alpha=alpha, method=method)

    @staticmethod
    def _ulcer_index_series(series: pl.Series) -> float:
        """Compute ulcer index for a single returns series, NaN for fewer than two rows."""
        # On an empty row the asset is still in the drawdown of the row before.
        dd = track_record(drawdown_series(series)).forward_fill()
        n = len(dd)
        if n < 2:
            return float("nan")
        return float(np.sqrt(float((dd**2).sum()) / (n - 1)))

    @columnwise_stat
    def ulcer_index(self, series: pl.Series) -> float:
        """Calculate the Ulcer Index (downside risk measurement).

        Measures the depth and duration of drawdowns as the root mean square
        of squared drawdowns: sqrt(sum(dd²) / (n - 1)). A row without a return
        keeps the drawdown of the row before.

        Args:
            series (pl.Series): The series to calculate ulcer index for.

        Returns:
            float: Ulcer Index value, ``float("nan")`` when the asset has
                fewer than two returns.

        """
        return self._ulcer_index_series(series)

    @columnwise_stat
    def ulcer_performance_index(self, series: pl.Series, rf: float = 0.0) -> float:
        """Calculate the Ulcer Performance Index (UPI).

        Risk-adjusted return using Ulcer Index as the risk measure:
        (compounded_return - rf) / ulcer_index.

        Args:
            series (pl.Series): The series to calculate UPI for.
            rf (float): Risk-free rate. Defaults to 0.

        Returns:
            float: Ulcer Performance Index.


        Returns NaN when:
            ``float("nan")`` when the ulcer index is zero (no drawdowns).
        """
        comp = compounded_return(series)
        ui = self._ulcer_index_series(series)
        return float("nan") if ui == 0 else (comp - rf) / ui

    @columnwise_stat
    def serenity_index(self, series: pl.Series, rf: float = 0.0) -> float:
        """Calculate the Serenity Index.

        Combines the Ulcer Index with a CVaR-based pitfall measure:
        (sum_returns - rf) / (ulcer_index * pitfall), where
        pitfall = -CVaR(drawdowns) / std(returns), using the parametric
        (Gaussian) CVaR as QuantStats does.

        Args:
            series (pl.Series): The series to calculate serenity index for.
            rf (float): Risk-free rate. Defaults to 0.

        Returns:
            float: Serenity Index.


        Returns NaN when:
            ``float("nan")`` when the returns have zero (or undefined) standard
            deviation or the denominator ``ulcer_index * pitfall`` is zero.
        """
        std_val = cast(float, series.std())
        if not std_val:
            return float("nan")  # indeterminate: zero variance

        # Negate drawdowns to match quantstats sign convention (negative = below peak)
        dd_neg = -drawdown_series(series)
        cvar_val = self._gaussian_expected_shortfall(0.05, series_mean(dd_neg), cast(float, dd_neg.std()))

        pitfall = -cvar_val / std_val
        ui = self._ulcer_index_series(series)
        denominator = ui * pitfall
        return float("nan") if denominator == 0 else (float(series.sum()) - rf) / denominator

    @columnwise_stat
    def win_rate(self, series: pl.Series) -> float:
        """Calculate the win ratio for a period.

        Args:
            series (pl.Series): The series to calculate win rate for.

        Returns:
            float: The win rate value.


        Returns NaN when:
            ``float("nan")`` when there are neither gains nor losses.
        """
        num_pos = self._positive(series).count()
        num_nonzero = series.filter(series != 0).count()
        return float(num_pos / num_nonzero) if num_nonzero else float("nan")
