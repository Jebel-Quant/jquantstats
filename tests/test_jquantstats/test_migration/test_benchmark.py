"""Migration tests for benchmark-dependent stats against quantstats."""

import numpy as np
import polars as pl
import pytest
import quantstats as qs

from jquantstats import Data

from ..tolerances import TOL_ESTIMATE, TOL_PARITY


@pytest.fixture
def aligned(pandas_frame):
    """AAPL and SPY aligned on common dates, dropping the leading SPY NaN."""
    return pandas_frame[["AAPL", "SPY -- Benchmark"]].dropna()


def _treynor(frame) -> float:
    """Treynor ratio of AAPL against SPY for an aligned pandas frame."""
    data = Data.from_returns(
        returns=pl.DataFrame({"date": frame.index.to_numpy(), "AAPL": frame["AAPL"].to_numpy()}),
        benchmark=pl.DataFrame({"date": frame.index.to_numpy(), "SPY": frame["SPY -- Benchmark"].to_numpy()}),
        date_col="date",
    )
    return data.stats.treynor_ratio(periods=252)["AAPL"]


def test_information_ratio(stats, aapl, benchmark_pd):
    """Neither library annualises by default, so the raw ratios agree directly."""
    x = stats.information_ratio(periods_per_year=252)
    y = qs.stats.information_ratio(aapl, benchmark=benchmark_pd)
    assert x["AAPL"] == pytest.approx(y, abs=TOL_ESTIMATE)


def test_information_ratio_no_annualise(stats, aapl, benchmark_pd):
    """annualise=False matches the raw QuantStats information ratio directly."""
    x = stats.information_ratio(periods_per_year=252, annualise=False)
    y = qs.stats.information_ratio(aapl, benchmark=benchmark_pd)
    assert x["AAPL"] == pytest.approx(y, abs=TOL_ESTIMATE)


def test_r_squared(stats, aligned):
    """Series are inner-joined on Date to handle the leading NaN in SPY."""
    x = stats.r_squared()
    y = qs.stats.r_squared(aligned["AAPL"], benchmark=aligned["SPY -- Benchmark"])
    assert x["AAPL"] == pytest.approx(y, abs=TOL_PARITY)


def test_greeks_beta(stats, aligned):
    """Series are inner-joined on Date to handle the leading NaN in SPY."""
    x = stats.greeks()
    y = qs.stats.greeks(aligned["AAPL"], benchmark=aligned["SPY -- Benchmark"])
    assert x["AAPL"]["beta"] == pytest.approx(y["beta"], abs=TOL_PARITY)


def test_greeks_alpha(stats, aligned):
    """periods_per_year=252 set explicitly on both sides to match annualisation factor."""
    x = stats.greeks(periods_per_year=252)
    y = qs.stats.greeks(aligned["AAPL"], benchmark=aligned["SPY -- Benchmark"], periods=252)
    assert x["AAPL"]["alpha"] == pytest.approx(y["alpha"], abs=TOL_PARITY)


# ── treynor_ratio ─────────────────────────────────────────────────────────────
# NOTE: treynor_ratio is NOT compared against quantstats value — quantstats uses
# comp(returns) / beta (total compounded return) while jquantstats uses
# cagr(returns) / beta (annualised return, the standard financial definition).
# The two agree over exactly one year of data.


def test_treynor_ratio_is_cagr_over_beta(aligned):
    """treynor_ratio() divides the annualised return, not the total return, by beta."""
    returns, benchmark = aligned["AAPL"], aligned["SPY -- Benchmark"]
    cagr = (1.0 + returns).prod() ** (252 / len(returns)) - 1.0
    beta = returns.cov(benchmark) / benchmark.var()
    assert _treynor(aligned) == pytest.approx(cagr / beta, rel=1e-9)


def test_treynor_ratio_matches_quantstats_over_one_year(aligned):
    """Over 252 observations the annualised and the total return are the same."""
    year = aligned.iloc[-252:]
    expected = qs.stats.treynor_ratio(year["AAPL"], year["SPY -- Benchmark"])
    assert _treynor(year) == pytest.approx(expected, rel=1e-9)


def test_treynor_ratio_finite(stats):
    """treynor_ratio() returns a finite value for real benchmark data."""
    val = stats.treynor_ratio()["AAPL"]
    assert np.isfinite(val)


def test_treynor_ratio_sign_consistent_with_cagr(stats):
    """treynor_ratio() sign matches cagr() since beta is positive for AAPL vs SPY."""
    tr = stats.treynor_ratio()["AAPL"]
    cagr = stats.cagr(periods=252)["AAPL"]
    beta = stats.greeks()["AAPL"]["beta"]
    if beta > 0:
        assert (tr > 0) == (cagr > 0)


def test_treynor_ratio_returns_dict(stats):
    """treynor_ratio() returns a dict keyed by asset name."""
    result = stats.treynor_ratio()
    assert isinstance(result, dict)
    assert "AAPL" in result


# ── avg_drawdown ──────────────────────────────────────────────────────────────
# NOTE: jquantstats avg_drawdown averages underwater periods. quantstats has no such
# function; its report averages the deepest point of each drawdown episode.


def test_avg_drawdown_less_extreme_than_max(stats):
    """avg_drawdown() is less extreme (closer to 0) than max_drawdown()."""
    avg_dd = stats.avg_drawdown()["AAPL"]
    max_dd = stats.max_drawdown()["AAPL"]
    # max_dd is negative; avg_dd should be between max_dd and 0
    assert max_dd <= avg_dd <= 0


# ── r_squared with explicit benchmark name ────────────────────────────────────


def test_r_squared_returns_dict(stats):
    """r_squared() returns a dict keyed by asset name."""
    result = stats.r_squared()
    assert isinstance(result, dict)
    assert "AAPL" in result


# ── information_ratio structure ────────────────────────────────────────────────


def test_information_ratio_returns_dict(stats):
    """information_ratio() returns a dict keyed by asset name."""
    result = stats.information_ratio()
    assert isinstance(result, dict)
    assert "AAPL" in result


def test_information_ratio_annualised_greater_than_raw(stats):
    """Annualised IR (annualise=True) > raw IR (annualise=False) for ppy > 1."""
    raw = stats.information_ratio(periods_per_year=252, annualise=False)["AAPL"]
    ann = stats.information_ratio(periods_per_year=252, annualise=True)["AAPL"]
    # Scaling by sqrt(252) > 1 always increases magnitude; signs must agree.
    assert (ann > 0) == (raw > 0)
    assert abs(ann) > abs(raw)
