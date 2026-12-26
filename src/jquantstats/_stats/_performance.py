"""Risk-adjusted return ratios for financial data.

This module owns the ratio family: Sharpe and Sortino, Omega, and the
probabilistic / smart / adjusted variants derived from them. Two concerns that
previously shared this module were split out, taking it from 714 lines to ~460:

- concentration (HHI) → :mod:`jquantstats._stats._concentration`
- benchmark-relative and factor metrics → :mod:`jquantstats._stats._benchmark`

What remains is deliberately kept together: the ``probabilistic_*``, ``smart_*``
and ``adjusted_*`` methods are all defined in terms of the base ``sharpe`` and
``sortino`` ratios above them (via ``_probabilistic_ratio_from_base``), so
splitting them further would separate derived metrics from the ones they derive
from.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import numpy as np
import polars as pl
from scipy.stats import norm

from .._periods import resolve_periods, returns_per_year
from ._core import _mean, _std_is_negligible, _to_float, columnwise_stat
from ._internals import _annualization_factor, _downside_deviation

if TYPE_CHECKING:
    from ..data import Data

# ── Sharpe-ratio inference helpers ───────────────────────────────────────────
#
# Pure functions of the per-period (unannualized) Sharpe ratio and the return
# moments, so the published worked examples can be checked without building a
# return series that has exactly those moments.


def _sharpe_moments(series: pl.Series) -> tuple[float, int, float, float] | None:
    """Return ``(sharpe, n, skew, raw_kurtosis)`` per period, or None if undefined.

    Args:
        series: Returns, one observation per period.

    Returns:
        The unannualized Sharpe ratio, the number of non-null observations, the
        skewness and the raw (non-excess) kurtosis; ``None`` when the standard
        deviation is zero or missing, or the moments cannot be computed.
    """
    std_val = cast(float | None, series.std(ddof=1))
    skew_val = series.skew(bias=False)
    kurt_val = series.kurtosis(bias=False)
    if std_val is None or std_val == 0 or skew_val is None or kurt_val is None:
        return None
    return _mean(series) / std_val, series.count(), float(skew_val), float(kurt_val) + 3


def _sharpe_se_numerator(sr: float, skew: float, raw_kurt: float) -> float:
    """Return ``1 - skew·SR + (kurt - 1)/4·SR²``, the Sharpe estimator's variance times ``n - 1``.

    Args:
        sr: Unannualized Sharpe ratio.
        skew: Skewness of returns.
        raw_kurt: Raw (non-excess) kurtosis of returns.

    Returns:
        The variance numerator of Bailey & López de Prado (2012).
    """
    return 1 - skew * sr + ((raw_kurt - 1) / 4) * sr**2


def _expected_max_sharpe(n_trials: int, trials_sharpe_variance: float) -> float:
    """Return the expected maximum Sharpe ratio across *n_trials* trials whose true Sharpe ratio is zero.

    This is ``SR₀`` of Bailey & López de Prado (2014), eq. (3).

    Args:
        n_trials: Number of independent trials (``>= 1``).
        trials_sharpe_variance: Cross-sectional variance of the trials' Sharpe
            ratios, in the same (per-period) units as the result.

    Returns:
        The expected maximum Sharpe ratio; zero for a single trial.
    """
    if n_trials == 1:
        return 0.0
    gamma = float(np.euler_gamma)
    z = (1 - gamma) * norm.ppf(1 - 1 / n_trials) + gamma * norm.ppf(1 - 1 / (n_trials * np.e))
    return float(np.sqrt(trials_sharpe_variance) * z)


def _deflated_sharpe_from_moments(
    sr: float, n: int, skew: float, raw_kurt: float, n_trials: int, trials_sharpe_variance: float
) -> float:
    """Return the deflated Sharpe ratio from per-period moments.

    Args:
        sr: Observed unannualized Sharpe ratio.
        n: Number of observations.
        skew: Skewness of returns.
        raw_kurt: Raw (non-excess) kurtosis of returns.
        n_trials: Number of independent trials.
        trials_sharpe_variance: Per-period variance of the trials' Sharpe ratios.

    Returns:
        The probability that the true Sharpe ratio exceeds ``SR₀``, or NaN when
        the estimator variance is non-positive.
    """
    numerator = _sharpe_se_numerator(sr, skew, raw_kurt)
    if numerator <= 0:
        return float("nan")  # indeterminate: non-positive estimator variance
    sr0 = _expected_max_sharpe(n_trials, trials_sharpe_variance)
    return float(norm.cdf((sr - sr0) * np.sqrt(n - 1) / np.sqrt(numerator)))


def _min_track_record_length_from_moments(
    sr: float, skew: float, raw_kurt: float, target_sr: float, confidence: float
) -> float:
    """Return the minimum track record length (in observations) from per-period moments.

    Args:
        sr: Observed unannualized Sharpe ratio.
        skew: Skewness of returns.
        raw_kurt: Raw (non-excess) kurtosis of returns.
        target_sr: Unannualized threshold Sharpe ratio.
        confidence: Required confidence level, in ``(0, 1)``.

    Returns:
        The number of observations needed; ``inf`` when ``sr <= target_sr``
        and NaN when the estimator variance is non-positive.
    """
    if sr <= target_sr:
        return float("inf")  # no track record is long enough
    numerator = _sharpe_se_numerator(sr, skew, raw_kurt)
    if numerator <= 0:
        return float("nan")  # indeterminate: non-positive estimator variance
    return float(1 + numerator * (norm.ppf(confidence) / (sr - target_sr)) ** 2)


# ── Risk statistics mixin ────────────────────────────────────────────────────


class _RiskStatsMixin:
    """Mixin providing risk-adjusted return ratios.

    Covers: Sharpe ratio, Sortino ratio, Omega, adjusted Sortino, and the
    probabilistic / smart variants of each.

    Cross-mixin dependencies:
        - _BasicStatsMixin: geometric_mean, autocorr_penalty

    Sibling mixins split out of this one, both composed into the same ``Stats``
    class so the public API is unchanged:
        - _ConcentrationStatsMixin: hhi_positive, hhi_negative
        - _BenchmarkStatsMixin: r_squared, information_ratio, greeks, treynor_ratio
    """

    _data: Data
    all: pl.DataFrame

    if TYPE_CHECKING:
        from .._protocol import DataLike

        data: DataLike

        def autocorr_penalty(self) -> dict[str, float]:
            """Defined on _BasicStatsMixin."""

        def geometric_mean(self) -> dict[str, float]:
            """Defined on _BasicStatsMixin."""

    # ── Sharpe & Sortino ──────────────────────────────────────────────────────

    @columnwise_stat
    def sharpe(self, series: pl.Series, periods: int | float | None = None) -> float:
        """Calculate the Sharpe ratio of asset returns.

        Args:
            series (pl.Series): The series to calculate Sharpe ratio for.
            periods (int, optional): Number of periods per year. Defaults to
                None, which infers the number from the data.

        Returns:
            float: The Sharpe ratio value.


        Returns NaN when:
            ``float("nan")`` when the standard deviation is missing (fewer than two
            observations) or numerically negligible.
        """
        periods = resolve_periods(periods, returns_per_year(self._data._periods_per_year, series))

        std_val = cast(float | None, series.std(ddof=1))
        mean_val = series.mean()
        mean_f = cast(float, mean_val) if mean_val is not None else 0.0

        if _std_is_negligible(std_val, mean_f):
            return float("nan")

        res = mean_f / cast(float, std_val)
        return float(res * _annualization_factor(periods))

    @columnwise_stat
    def sharpe_variance(self, series: pl.Series, periods: int | float | None = None) -> float:
        r"""Calculate the asymptotic variance of the Sharpe Ratio.

        .. math::
            \text{Var}(SR) = \frac{1 - S \cdot SR + \frac{K - 1}{4} SR^2}{T - 1}

        where:
            - \(S\) is the skewness of returns
            - \(K\) is the raw kurtosis of returns (3 for a normal distribution)
            - \(SR\) is the Sharpe ratio (unannualized)
            - \(T\) is the number of observations

        Args:
            series (pl.Series): The series to calculate Sharpe ratio variance for.
            periods (int | float, optional): Number of periods per year. Defaults to data periods.

        Returns:
            float: The asymptotic variance of the Sharpe ratio.
            If number of periods per year is provided or inferred from the data, the result is annualized.


        Returns NaN when:
            ``float("nan")`` when the standard deviation is zero/missing,
            skewness/kurtosis cannot be computed, or the estimated variance is
            non-positive.

        References:
            Bailey, D. H. and López de Prado, M. (2012). "The Sharpe Ratio
            Efficient Frontier". *Journal of Risk* 15(2), 3-44.
        """
        periods = resolve_periods(periods, returns_per_year(self._data._periods_per_year, series))
        moments = _sharpe_moments(series)
        if moments is None:
            return float("nan")  # indeterminate: zero/missing std or missing moments
        sr, n, skew, raw_kurt = moments
        numerator = _sharpe_se_numerator(sr, skew, raw_kurt)
        if numerator <= 0:
            return float("nan")  # indeterminate: non-positive estimator variance
        # Annualize by scaling with the number of periods
        return float(numerator / (n - 1) * _annualization_factor(periods, sqrt=False))

    @columnwise_stat
    def probabilistic_sharpe_ratio(self, series: pl.Series) -> float:
        r"""Calculate the probabilistic Sharpe ratio (PSR) against zero.

        The PSR (Bailey & López de Prado, 2012) is the probability that the
        true Sharpe ratio is greater than zero, given the length of the track
        record and the skewness and kurtosis of returns:

        .. math::
            PSR = \Phi\left(\frac{\widehat{SR}\sqrt{T-1}}
                  {\sqrt{1 - \hat\gamma_3 \widehat{SR} + \frac{\hat\gamma_4 - 1}{4}\widehat{SR}^2}}\right)

        where \(\widehat{SR}\) is the per-period (unannualized) Sharpe ratio,
        \(T\) the number of observations, \(\hat\gamma_3\) the skewness and
        \(\hat\gamma_4\) the raw kurtosis of returns. It equals
        :meth:`deflated_sharpe_ratio` with ``n_trials=1``.

        Args:
            series (pl.Series): The series to calculate probabilistic Sharpe ratio for.

        Returns:
            float: Probabilistic Sharpe ratio, in [0, 1].


        Returns NaN when:
            ``float("nan")`` when the standard deviation is zero/missing, moments
            are missing, or the estimated Sharpe variance is non-positive.

        References:
            Bailey, D. H. and López de Prado, M. (2012). "The Sharpe Ratio
            Efficient Frontier". *Journal of Risk* 15(2), 3-44.
        """
        moments = _sharpe_moments(series)
        if moments is None:
            return float("nan")  # indeterminate: zero/missing std or missing moments
        # A single trial involves no selection, so the threshold Sharpe ratio is zero.
        return _deflated_sharpe_from_moments(*moments, n_trials=1, trials_sharpe_variance=0.0)

    @columnwise_stat
    def deflated_sharpe_ratio(
        self,
        series: pl.Series,
        n_trials: int,
        trials_sharpe_variance: float | None = None,
        periods: int | float | None = None,
    ) -> float:
        r"""Calculate the deflated Sharpe ratio (DSR).

        The DSR (Bailey & López de Prado, 2014) is the probabilistic Sharpe
        ratio measured against the Sharpe ratio one would expect from the best
        of ``n_trials`` strategies with no skill, rather than against zero. It
        corrects the observed Sharpe ratio for selection bias across the
        strategies that were tried before this one was picked.

        .. math::
            SR_0 = \sqrt{V[\widehat{SR}_n]}\left((1-\gamma)\,\Phi^{-1}\!\left(1-\tfrac{1}{N}\right)
                   + \gamma\,\Phi^{-1}\!\left(1-\tfrac{1}{N e}\right)\right)

            DSR = \Phi\left(\frac{(\widehat{SR} - SR_0)\sqrt{T-1}}
                  {\sqrt{1 - \hat\gamma_3 \widehat{SR} + \frac{\hat\gamma_4 - 1}{4}\widehat{SR}^2}}\right)

        where \(\gamma\) is the Euler-Mascheroni constant, \(N\) the number of
        trials, \(T\) the number of observations, \(\hat\gamma_3\) the skewness
        and \(\hat\gamma_4\) the raw kurtosis of returns. All Sharpe ratios in
        the formula are per period (unannualized).

        Args:
            series (pl.Series): The series to calculate the deflated Sharpe ratio for.
            n_trials (int): Number of independent strategies tried, including
                this one. ``1`` means no selection, and the DSR reduces to the
                PSR against zero.
            trials_sharpe_variance (float, optional): Variance of the
                **annualized** Sharpe ratios across the trials. When omitted,
                every trial is assumed to be noise of the same length as this
                series, i.e. the variance of the Sharpe estimator under a zero
                true Sharpe ratio, ``periods / (T - 1)``. Pass the measured
                value when the trials are available: it is usually larger.
            periods (int | float, optional): Periods per year used to convert
                *trials_sharpe_variance* to per-period units. Defaults to the
                value inferred from the data.

        Returns:
            float: Probability, in [0, 1], that the true Sharpe ratio exceeds
            the expected maximum Sharpe ratio of ``n_trials`` unskilled trials.

        Raises:
            ValueError: If *n_trials* is less than 1 or *trials_sharpe_variance*
                is negative.

        Returns NaN when:
            ``float("nan")`` when the standard deviation is zero/missing, the
            moments cannot be computed, or the estimated Sharpe variance is
            non-positive.

        References:
            Bailey, D. H. and López de Prado, M. (2014). "The Deflated Sharpe
            Ratio: Correcting for Selection Bias, Backtest Overfitting and
            Non-Normality". *Journal of Portfolio Management* 40(5), 94-107.
        """
        periods = resolve_periods(periods, returns_per_year(self._data._periods_per_year, series))
        if n_trials < 1:
            raise ValueError(f"n_trials must be at least 1, got {n_trials}")  # noqa: TRY003
        if trials_sharpe_variance is not None and trials_sharpe_variance < 0:
            raise ValueError(f"trials_sharpe_variance must be non-negative, got {trials_sharpe_variance}")  # noqa: TRY003
        moments = _sharpe_moments(series)
        if moments is None:
            return float("nan")  # indeterminate: zero/missing std or missing moments
        sr, n, skew, raw_kurt = moments
        if trials_sharpe_variance is None:
            per_period_variance = 1 / (n - 1)
        else:
            per_period_variance = trials_sharpe_variance / _annualization_factor(periods, sqrt=False)
        return _deflated_sharpe_from_moments(sr, n, skew, raw_kurt, n_trials, per_period_variance)

    @columnwise_stat
    def min_track_record_length(
        self,
        series: pl.Series,
        target_sharpe: float = 0.0,
        confidence: float = 0.95,
        periods: int | float | None = None,
    ) -> float:
        r"""Calculate the minimum track record length (MinTRL).

        The MinTRL (Bailey & López de Prado, 2012) is the number of
        observations needed before the observed Sharpe ratio is significantly
        above *target_sharpe* at the given confidence level, allowing for the
        skewness and kurtosis of returns:

        .. math::
            MinTRL = 1 + \left(1 - \hat\gamma_3 \widehat{SR} + \frac{\hat\gamma_4 - 1}{4}\widehat{SR}^2\right)
                     \left(\frac{\Phi^{-1}(\alpha)}{\widehat{SR} - SR^*}\right)^2

        with per-period Sharpe ratios. A track record of exactly this length
        has a probabilistic Sharpe ratio against \(SR^*\) of \(\alpha\).

        Args:
            series (pl.Series): The series to calculate the MinTRL for.
            target_sharpe (float): **Annualized** threshold Sharpe ratio
                \(SR^*\). Defaults to 0.
            confidence (float): Confidence level \(\alpha\), in (0, 1).
                Defaults to 0.95.
            periods (int | float, optional): Periods per year used to convert
                *target_sharpe* to per-period units. Defaults to the value
                inferred from the data.

        Returns:
            float: Minimum number of observations (periods, not years); divide
            by ``periods_per_year`` for years. ``inf`` when the observed Sharpe
            ratio does not exceed *target_sharpe*.

        Raises:
            ValueError: If *confidence* is not strictly between 0 and 1.

        Returns NaN when:
            ``float("nan")`` when the standard deviation is zero/missing, the
            moments cannot be computed, or the estimated Sharpe variance is
            non-positive.

        References:
            Bailey, D. H. and López de Prado, M. (2012). "The Sharpe Ratio
            Efficient Frontier". *Journal of Risk* 15(2), 3-44.
        """
        periods = resolve_periods(periods, returns_per_year(self._data._periods_per_year, series))
        if not 0 < confidence < 1:
            raise ValueError(f"confidence must be strictly between 0 and 1, got {confidence}")  # noqa: TRY003
        moments = _sharpe_moments(series)
        if moments is None:
            return float("nan")  # indeterminate: zero/missing std or missing moments
        sr, _, skew, raw_kurt = moments
        target_sr = target_sharpe / _annualization_factor(periods)
        return _min_track_record_length_from_moments(sr, skew, raw_kurt, target_sr, confidence)

    @columnwise_stat
    def sortino(self, series: pl.Series, periods: int | float | None = None) -> float:
        """Calculate the Sortino ratio.

        The Sortino ratio is the mean return divided by downside deviation.
        Based on Red Rock Capital's Sortino ratio paper.

        Args:
            series (pl.Series): The series to calculate Sortino ratio for.
            periods (int, optional): Number of periods per year. Defaults to
                None, which infers the number from the data.

        Returns:
            float: The Sortino ratio value.


        Returns NaN when:
            ``float("nan")`` when both the mean return and the downside deviation
            are zero.
        """
        periods = resolve_periods(periods, returns_per_year(self._data._periods_per_year, series))
        downside_deviation = _downside_deviation(series)
        mean_f = _mean(series)
        if downside_deviation == 0.0:
            if mean_f > 0:
                return float("inf")
            elif mean_f < 0:  # pragma: no cover  # unreachable: no negatives ⟹ mean ≥ 0
                return float("-inf")
            else:
                return float("nan")  # indeterminate: zero mean and zero downside deviation
        ratio = mean_f / downside_deviation
        return float(ratio * _annualization_factor(periods))

    @columnwise_stat
    def omega(
        self,
        series: pl.Series,
        rf: float = 0.0,
        required_return: float = 0.0,
        periods: int | float | None = None,
    ) -> float:
        """Calculate the Omega ratio.

        The Omega ratio is the probability-weighted ratio of gains to losses
        relative to a threshold return.  It is computed as the sum of returns
        above the threshold divided by the absolute sum of returns below it.

        Args:
            series (pl.Series): The series to calculate Omega ratio for.
            rf (float): Annualised risk-free rate. Defaults to 0.0.
            required_return (float): Annualised minimum acceptable return
                threshold. Defaults to 0.0.
            periods (int | float | None): Number of periods per year. Defaults
                to the value inferred from the data.

        Returns:
            float: The Omega ratio, or NaN when the denominator is zero or
                when ``required_return <= -1``.

        Note:
            See https://en.wikipedia.org/wiki/Omega_ratio for details.

        """
        periods = resolve_periods(periods, returns_per_year(self._data._periods_per_year, series))
        if required_return <= -1:
            return float("nan")

        # Subtract per-period risk-free rate from returns when rf is non-zero.
        if rf != 0.0:
            rf_per_period = float((1.0 + rf) ** (1.0 / periods) - 1.0)
            series = series - rf_per_period

        # Convert annualised required return to a per-period threshold.
        return_threshold = float((1.0 + required_return) ** (1.0 / periods) - 1.0)

        returns_less_thresh = series - return_threshold

        numer = float(returns_less_thresh.filter(returns_less_thresh > 0.0).sum())
        denom = float(-returns_less_thresh.filter(returns_less_thresh < 0.0).sum())

        if denom <= 0.0:
            return float("nan")
        return numer / denom

    @staticmethod
    def _probabilistic_ratio_from_base(base: float, series: pl.Series) -> float:
        """Compute the probabilistic ratio given an observed unannualized base ratio.

        Uses the formula: norm.cdf(base / sigma), where
        sigma = sqrt((1 - skew·base + (kurt-1)/4·base²) / (n-1)) with *raw*
        kurtosis (Bailey & Lopez de Prado, 2012). Polars returns excess
        kurtosis, so the ``(kurt-1)/4`` term is ``(excess+2)/4``; it reduces to
        Lo's ``(1 + base²/2) / (n-1)`` for normally distributed returns.

        Args:
            base (float): Unannualized observed ratio (e.g. Sortino).
            series (pl.Series): The original returns series (for moments and n).

        Returns:
            float: Probabilistic ratio in [0, 1].


        Returns NaN when:
            ``float("nan")`` when moments are missing, there are fewer than two
            observations, or the estimated variance is non-positive.
        """
        n = series.count()
        skew_val = series.skew(bias=False)
        kurt_val = series.kurtosis(bias=False)
        if skew_val is None or kurt_val is None or n <= 1:
            return float("nan")  # indeterminate: missing moments or insufficient data
        raw_kurt = float(kurt_val) + 3  # polars returns excess kurtosis
        variance = (1 - float(skew_val) * base + ((raw_kurt - 1) / 4) * base**2) / (n - 1)
        if variance <= 0:
            return float("nan")  # indeterminate: non-positive variance
        return float(norm.cdf(base / np.sqrt(variance)))

    @columnwise_stat
    def probabilistic_sortino_ratio(self, series: pl.Series, periods: int | float | None = None) -> float:
        """Calculate the Probabilistic Sortino Ratio.

        The probability that the observed Sortino ratio is greater than zero,
        accounting for estimation uncertainty via skewness and kurtosis.

        Args:
            series (pl.Series): The series to calculate the ratio for.
            periods (int | float, optional): Accepted for API compatibility; has no effect
                since the base ratio is un-annualized.

        Returns:
            float: Probabilistic Sortino ratio in [0, 1].


        Returns NaN when:
            ``float("nan")`` when the downside deviation is zero, moments are
            missing, or the estimated variance is non-positive.
        """
        resolve_periods(periods, self._data._periods_per_year)  # has no effect, but a wrong value is still a mistake
        downside_deviation = _downside_deviation(series)
        mean_f = _mean(series)
        if downside_deviation == 0.0:
            return float("nan")  # indeterminate: zero downside deviation
        base = float(mean_f / downside_deviation)
        return self._probabilistic_ratio_from_base(base, series)

    @columnwise_stat
    def probabilistic_adjusted_sortino_ratio(self, series: pl.Series, periods: int | float | None = None) -> float:
        """Calculate the Probabilistic Adjusted Sortino Ratio.

        The probability that the observed adjusted Sortino ratio (divided by sqrt(2)
        for Sharpe comparability) is greater than zero, accounting for estimation
        uncertainty via skewness and kurtosis.

        Args:
            series (pl.Series): The series to calculate the ratio for.
            periods (int | float, optional): Accepted for API compatibility; has no effect
                since the base ratio is un-annualized.

        Returns:
            float: Probabilistic adjusted Sortino ratio in [0, 1].


        Returns NaN when:
            ``float("nan")`` when the downside deviation is zero, moments are
            missing, or the estimated variance is non-positive.
        """
        resolve_periods(periods, self._data._periods_per_year)  # has no effect, but a wrong value is still a mistake
        downside_deviation = _downside_deviation(series)
        mean_f = _mean(series)
        if downside_deviation == 0.0:
            return float("nan")  # indeterminate: zero downside deviation
        base = float(mean_f / downside_deviation) / np.sqrt(2)
        return self._probabilistic_ratio_from_base(base, series)

    def probabilistic_ratio(
        self,
        base: str | Callable[[pl.Series], float] = "sharpe",
    ) -> dict[str, float]:
        r"""Generic probabilistic ratio for any base metric.

        Computes the probability that the observed ratio is greater than zero,
        accounting for estimation uncertainty via skewness and kurtosis using
        the Lopez de Prado (2018) framework.

        Args:
            base: Base ratio to use. Either:

                - A string: ``'sharpe'``, ``'sortino'``, ``'adjusted_sortino'``.
                - A callable ``(series: pl.Series) -> float`` returning the
                  **unannualized** ratio for a single series.

        Returns:
            dict[str, float]: Probabilistic ratio in ``[0, 1]`` per asset.

        Raises:
            ValueError: If *base* is an unrecognised string.


        Returns NaN when:
            Entries are ``float("nan")`` when the base ratio is undefined (zero
            standard deviation / zero downside deviation), moments are missing, or
            the estimated variance is non-positive.
        """

        def _sharpe_base(s: pl.Series) -> float:
            """Return the per-period Sharpe ratio (mean / std, ddof=1) of *s*."""
            mean_val = _mean(s)
            std_val = cast(float, s.std(ddof=1))
            if not std_val or std_val == 0:
                return float("nan")
            return mean_val / std_val

        def _sortino_base(s: pl.Series) -> float:
            """Return the per-period Sortino ratio (mean / downside_dev) of *s*."""
            downside_sum = _to_float((s.filter(s < 0) ** 2).sum())
            downside_dev = float(np.sqrt(downside_sum / s.count()))
            if downside_dev == 0.0:
                return float("nan")
            return _mean(s) / downside_dev

        _builtin: dict[str, Callable[[pl.Series], float]] = {
            "sharpe": _sharpe_base,
            "sortino": _sortino_base,
            "adjusted_sortino": lambda s: _sortino_base(s) / float(np.sqrt(2)),
        }

        if isinstance(base, str):
            if base not in _builtin:
                raise ValueError(f"base must be one of {list(_builtin)}, got {base!r}")  # noqa: TRY003
            base_fn = _builtin[base]
        else:
            base_fn = base

        result: dict[str, float] = {}
        for col, series in self._data.items():
            base_val = base_fn(series)
            if np.isnan(base_val):
                result[col] = float("nan")
            else:
                result[col] = _RiskStatsMixin._probabilistic_ratio_from_base(base_val, series)
        return result

    def smart_sharpe(self, periods: int | float | None = None) -> dict[str, float]:
        """Calculate the Smart Sharpe ratio (Sharpe with autocorrelation penalty).

        Divides the Sharpe ratio by the autocorrelation penalty to account for
        return autocorrelation that can artificially inflate risk-adjusted metrics.

        Args:
            periods (int | float, optional): Number of periods per year. Defaults to periods_per_year.

        Returns:
            dict[str, float]: Dictionary mapping asset names to Smart Sharpe ratios.

        """
        sharpe_data = self.sharpe(periods=periods)
        penalty_data = self.autocorr_penalty()
        return {k: sharpe_data[k] / penalty_data[k] for k in sharpe_data}

    def smart_sortino(self, periods: int | float | None = None) -> dict[str, float]:
        """Calculate the Smart Sortino ratio (Sortino with autocorrelation penalty).

        Divides the Sortino ratio by the autocorrelation penalty to account for
        return autocorrelation that can artificially inflate risk-adjusted metrics.

        Args:
            periods (int | float, optional): Number of periods per year. Defaults to periods_per_year.

        Returns:
            dict[str, float]: Dictionary mapping asset names to Smart Sortino ratios.

        """
        sortino_data = self.sortino(periods=periods)
        penalty_data = self.autocorr_penalty()
        return {k: sortino_data[k] / penalty_data[k] for k in sortino_data}

    def adjusted_sortino(self, periods: int | float | None = None) -> dict[str, float]:
        """Calculate Jack Schwager's adjusted Sortino ratio.

        This adjustment allows for direct comparison to Sharpe ratio.
        See: https://archive.is/wip/2rwFW.

        Args:
            periods (int, optional): Number of periods per year. Defaults to
                None, which infers the number from the data.

        Returns:
            dict[str, float]: Dictionary mapping asset names to adjusted Sortino ratios.

        """
        sortino_data = self.sortino(periods=periods)
        return {k: v / np.sqrt(2) for k, v in sortino_data.items()}
