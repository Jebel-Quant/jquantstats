"""Tests for the deflated Sharpe ratio and the minimum track record length."""

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from scipy.stats import norm

from jquantstats import Data
from jquantstats._stats._performance import (
    _deflated_sharpe_from_moments,
    _expected_max_sharpe,
    _min_track_record_length_from_moments,
)


def _data(values: np.ndarray, name: str = "asset") -> Data:
    """Build a daily Data object from a returns array."""
    start = date(2020, 1, 1)
    dates = [start + timedelta(days=i) for i in range(len(values))]
    return Data.from_returns(returns=pl.DataFrame({"Date": dates, name: values}))


@pytest.fixture
def skilled():
    """A long, clearly profitable return series with fat tails."""
    rng = np.random.default_rng(42)
    return _data(0.001 + 0.01 * rng.standard_t(df=5, size=2000))


# ── Worked example from Bailey & López de Prado (2014) ───────────────────────


def test_dsr_paper_example():
    """Reproduce the numerical example of the DSR paper (DSR ≈ 0.9004).

    Annualized SR 2.5 from 1250 daily observations (250 per year), 100 trials
    with annualized Sharpe variance 0.5, skewness -3 and kurtosis 10.
    """
    sr = 2.5 / np.sqrt(250)
    trials_variance = 0.5 / 250
    sr0 = _expected_max_sharpe(100, trials_variance)
    assert sr0 == pytest.approx(0.1132, abs=1e-4)
    dsr = _deflated_sharpe_from_moments(sr, 1250, -3.0, 10.0, 100, trials_variance)
    assert dsr == pytest.approx(0.9004, abs=1e-3)


def test_expected_max_sharpe_single_trial_is_zero():
    """With one trial there is no selection, so SR₀ is zero."""
    assert _expected_max_sharpe(1, 0.5) == 0.0


def test_expected_max_sharpe_grows_with_trials():
    """More trials raise the bar the observed Sharpe ratio must clear."""
    values = [_expected_max_sharpe(n, 1.0) for n in (2, 10, 100, 1000)]
    assert values == sorted(values)
    assert values[0] > 0


def test_dsr_non_positive_variance_is_nan():
    """A non-positive estimator variance makes the DSR indeterminate."""
    assert np.isnan(_deflated_sharpe_from_moments(1.0, 100, 10.0, 3.0, 10, 0.01))


# ── Minimum track record length ──────────────────────────────────────────────


def test_min_trl_normal_closed_form():
    """For normal returns MinTRL = 1 + (1 + SR²/2)·(z / (SR - SR*))²."""
    sr, target = 0.1, 0.02
    z = norm.ppf(0.95)
    expected = 1 + (1 + sr**2 / 2) * (z / (sr - target)) ** 2
    assert _min_track_record_length_from_moments(sr, 0.0, 3.0, target, 0.95) == pytest.approx(expected)


def test_min_trl_matches_psr_at_threshold():
    """A track record of exactly MinTRL observations has PSR equal to the confidence level."""
    sr, skew, kurt, target, confidence = 0.08, -0.7, 6.0, 0.03, 0.9
    n = _min_track_record_length_from_moments(sr, skew, kurt, target, confidence)
    numerator = 1 - skew * sr + (kurt - 1) / 4 * sr**2
    psr = norm.cdf((sr - target) * np.sqrt(n - 1) / np.sqrt(numerator))
    assert psr == pytest.approx(confidence)


def test_min_trl_below_target_is_inf():
    """No track record is long enough when the Sharpe ratio does not beat the target."""
    assert _min_track_record_length_from_moments(0.01, 0.0, 3.0, 0.01, 0.95) == float("inf")


def test_min_trl_non_positive_variance_is_nan():
    """A non-positive estimator variance makes MinTRL indeterminate."""
    assert np.isnan(_min_track_record_length_from_moments(1.0, 10.0, 3.0, 0.0, 0.95))


# ── Public API on Data.stats ─────────────────────────────────────────────────


def test_dsr_single_trial_matches_psr_formula(skilled):
    """With one trial the DSR is the PSR against zero (Bailey & López de Prado variance)."""
    series = skilled.returns["asset"]
    n = series.count()
    sr = series.mean() / series.std()
    skew = series.skew(bias=False)
    kurt = series.kurtosis(bias=False) + 3
    expected = norm.cdf(sr * np.sqrt(n - 1) / np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr**2))
    assert skilled.stats.deflated_sharpe_ratio(n_trials=1)["asset"] == pytest.approx(expected)


def test_dsr_decreases_with_trials(skilled):
    """Trying more strategies deflates the observed Sharpe ratio."""
    dsr = [skilled.stats.deflated_sharpe_ratio(n_trials=n)["asset"] for n in (1, 10, 1000)]
    assert dsr[0] > dsr[1] > dsr[2]


def test_dsr_default_variance_is_null_estimator_variance(skilled):
    """Omitting trials_sharpe_variance equals passing periods / (T - 1)."""
    n = skilled.returns["asset"].count()
    periods = skilled.stats.periods_per_year
    default = skilled.stats.deflated_sharpe_ratio(n_trials=50)["asset"]
    explicit = skilled.stats.deflated_sharpe_ratio(n_trials=50, trials_sharpe_variance=periods / (n - 1))["asset"]
    assert default == pytest.approx(explicit)


def test_dsr_trials_variance_is_annualized(skilled):
    """trials_sharpe_variance is converted with periods; larger variance lowers the DSR."""
    low = skilled.stats.deflated_sharpe_ratio(n_trials=20, trials_sharpe_variance=0.1, periods=252)["asset"]
    high = skilled.stats.deflated_sharpe_ratio(n_trials=20, trials_sharpe_variance=1.0, periods=252)["asset"]
    assert 0 <= high < low <= 1


@pytest.mark.parametrize("n_trials", [0, -3])
def test_dsr_rejects_invalid_trials(skilled, n_trials):
    """n_trials below one is an error."""
    with pytest.raises(ValueError, match="n_trials"):
        skilled.stats.deflated_sharpe_ratio(n_trials=n_trials)


def test_dsr_rejects_negative_variance(skilled):
    """A negative cross-sectional variance is an error."""
    with pytest.raises(ValueError, match="trials_sharpe_variance"):
        skilled.stats.deflated_sharpe_ratio(n_trials=5, trials_sharpe_variance=-0.1)


def test_min_trl_api_matches_helper(skilled):
    """The public method converts the annualized target and returns observations."""
    series = skilled.returns["asset"]
    sr = series.mean() / series.std()
    skew = series.skew(bias=False)
    kurt = series.kurtosis(bias=False) + 3
    expected = _min_track_record_length_from_moments(sr, skew, kurt, 0.5 / np.sqrt(252), 0.99)
    result = skilled.stats.min_track_record_length(target_sharpe=0.5, confidence=0.99, periods=252)
    assert result["asset"] == pytest.approx(expected)


def test_min_trl_uses_inferred_periods(skilled):
    """Without periods the annualization factor comes from the data."""
    periods = skilled.stats.periods_per_year
    inferred = skilled.stats.min_track_record_length(target_sharpe=0.3)["asset"]
    explicit = skilled.stats.min_track_record_length(target_sharpe=0.3, periods=periods)["asset"]
    assert inferred == pytest.approx(explicit)


def test_min_trl_losing_strategy_is_inf():
    """A strategy with a negative Sharpe ratio never becomes significant."""
    rng = np.random.default_rng(0)
    data = _data(-0.001 + 0.01 * rng.standard_normal(500))
    assert data.stats.min_track_record_length()["asset"] == float("inf")


@pytest.mark.parametrize("confidence", [0.0, 1.0, 1.5, -0.1])
def test_min_trl_rejects_invalid_confidence(skilled, confidence):
    """Confidence must lie strictly between 0 and 1."""
    with pytest.raises(ValueError, match="confidence"):
        skilled.stats.min_track_record_length(confidence=confidence)


@pytest.mark.parametrize(
    "call",
    [
        lambda s: s.deflated_sharpe_ratio(n_trials=10),
        lambda s: s.min_track_record_length(),
    ],
)
@pytest.mark.parametrize(
    "values",
    [
        np.zeros(50),  # zero standard deviation
        np.array([1.0, -0.5, 0.25]),  # too short for kurtosis
    ],
)
def test_indeterminate_inputs_are_nan(call, values):
    """Zero volatility or too few observations give NaN, as for the PSR."""
    assert np.isnan(call(_data(values).stats)["asset"])
