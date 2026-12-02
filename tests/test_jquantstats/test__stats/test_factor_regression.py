"""Tests for multi-factor regression (`Stats.factor_regression`)."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from jquantstats import Data
from jquantstats._stats._factor import _ols

N = 400
BETAS = np.array([1.1, -0.4, 0.3])
NAMES = ["mkt", "smb", "hml"]


@pytest.fixture
def dates() -> list[date]:
    """Consecutive daily dates."""
    return [date(2020, 1, 1) + timedelta(days=i) for i in range(N)]


@pytest.fixture
def factor_values() -> np.ndarray:
    """Three independent factor return series."""
    return np.random.default_rng(0).normal(0, 0.01, (N, 3))


@pytest.fixture
def fund(factor_values) -> np.ndarray:
    """Returns loading on the factors with known betas plus noise."""
    noise = np.random.default_rng(1).normal(0, 0.002, N)
    return 0.0002 + factor_values @ BETAS + noise


@pytest.fixture
def factors(dates, factor_values) -> pl.DataFrame:
    """The factors as a dated frame."""
    return pl.DataFrame({"Date": dates, **dict(zip(NAMES, factor_values.T, strict=True))})


@pytest.fixture
def data(dates, fund, factor_values) -> Data:
    """A dated Data object with the market factor as benchmark."""
    return Data.from_returns(
        returns=pl.DataFrame({"Date": dates, "fund": fund}),
        benchmark=pl.DataFrame({"Date": dates, "mkt": factor_values[:, 0]}),
    )


def _reference(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Textbook OLS via the normal equations."""
    n, k = x.shape
    design = np.column_stack([np.ones(n), x])
    inv = np.linalg.inv(design.T @ design)
    coef = inv @ design.T @ y
    resid = y - design @ coef
    sigma2 = resid @ resid / (n - k - 1)
    t_stats = coef / np.sqrt(sigma2 * np.diag(inv))
    r2 = 1 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean()))
    return coef, t_stats, r2, 1 - (1 - r2) * (n - 1) / (n - k - 1)


# ── Numerics ─────────────────────────────────────────────────────────────────


def test_matches_normal_equations(data, factors, fund, factor_values):
    """Coefficients, t-stats and fit agree with the textbook OLS formulas."""
    result = data.stats.factor_regression(factors, periods=252).row(0, named=True)
    coef, t_stats, r2, adj_r2 = _reference(fund, factor_values)

    assert result["asset"] == "fund"
    assert result["n_obs"] == N
    assert result["alpha"] == pytest.approx(coef[0] * 252)
    assert result["alpha_tstat"] == pytest.approx(t_stats[0])
    for j, name in enumerate(NAMES, start=1):
        assert result[f"beta_{name}"] == pytest.approx(coef[j])
        assert result[f"tstat_{name}"] == pytest.approx(t_stats[j])
    assert result["r_squared"] == pytest.approx(r2)
    assert result["adj_r_squared"] == pytest.approx(adj_r2)


def test_recovers_true_betas(data, factors):
    """With small noise the estimated betas are close to the true ones."""
    result = data.stats.factor_regression(factors).row(0, named=True)
    np.testing.assert_allclose([result[f"beta_{n}"] for n in NAMES], BETAS, atol=0.03)


def test_column_layout(data, factors):
    """One row per asset (benchmark included), betas and t-stats per factor."""
    result = data.stats.factor_regression(factors)
    assert result["asset"].to_list() == ["fund", "mkt"]
    assert result.columns == [
        "asset",
        "n_obs",
        "alpha",
        "alpha_tstat",
        "beta_mkt",
        "tstat_mkt",
        "beta_smb",
        "tstat_smb",
        "beta_hml",
        "tstat_hml",
        "r_squared",
        "adj_r_squared",
    ]


def test_single_factor_reproduces_greeks(data, factors):
    """Regressing on the benchmark alone gives the same alpha and beta as greeks."""
    result = data.stats.factor_regression(factors.select("Date", "mkt"))
    greeks = data.stats.greeks()["fund"]
    fund = result.filter(pl.col("asset") == "fund").row(0, named=True)
    assert fund["beta_mkt"] == pytest.approx(greeks["beta"])
    assert fund["alpha"] == pytest.approx(greeks["alpha"])


def test_exact_fit_has_nan_tstats(data, factors):
    """The benchmark regressed on itself is an exact fit: R² = 1, t-stats undefined."""
    row = data.stats.factor_regression(factors.select("Date", "mkt")).row(1, named=True)
    assert row["asset"] == "mkt"
    assert row["beta_mkt"] == pytest.approx(1.0)
    assert row["r_squared"] == pytest.approx(1.0)
    assert np.isnan(row["tstat_mkt"])
    assert np.isnan(row["alpha_tstat"])


def test_ols_constant_dependent_variable():
    """A constant y has no variance to explain, so R² is NaN."""
    x = np.random.default_rng(2).normal(size=(20, 1))
    coef, _, r2, adj_r2 = _ols(np.full(20, 0.01), x)
    assert coef[1] == pytest.approx(0.0, abs=1e-12)
    assert np.isnan(r2)
    assert np.isnan(adj_r2)


# ── Alignment ────────────────────────────────────────────────────────────────


def test_aligns_on_dates_inner_join(data, factors):
    """Factors covering only part of the period restrict the sample to the overlap."""
    shuffled = factors.slice(50, 200).sample(fraction=1.0, shuffle=True, seed=3)
    result = data.stats.factor_regression(shuffled).row(0, named=True)
    full = data.stats.factor_regression(factors.slice(50, 200)).row(0, named=True)
    assert result["n_obs"] == 200
    assert result["beta_mkt"] == pytest.approx(full["beta_mkt"])


def test_date_column_name_and_dtype_may_differ(data, factors, dates):
    """The factor frame's date column is matched whatever it is called or its time unit."""
    renamed = factors.rename({"Date": "when"}).with_columns(pl.col("when").cast(pl.Datetime("ms")))
    a = data.stats.factor_regression(renamed)
    b = data.stats.factor_regression(factors)
    assert a.equals(b)


def test_missing_and_non_finite_rows_are_dropped(data, factors):
    """Rows with a null or non-finite factor value are left out of the fit."""
    holes = factors.with_columns(
        pl.when(pl.int_range(pl.len()) % 10 == 0).then(None).otherwise(pl.col("smb")).alias("smb"),
        pl.when(pl.int_range(pl.len()) == 5).then(float("inf")).otherwise(pl.col("hml")).alias("hml"),
    )
    result = data.stats.factor_regression(holes).row(0, named=True)
    assert result["n_obs"] == N - N // 10 - 1
    assert np.isfinite(result["beta_smb"])


def test_positional_alignment_without_dates(fund, factor_values):
    """Integer-indexed returns and date-free factors are aligned row by row."""
    data = Data(returns=pl.DataFrame({"fund": fund}), index=pl.DataFrame({"idx": list(range(N))}))
    factors = pl.DataFrame(dict(zip(NAMES, factor_values.T, strict=True)))
    result = data.stats.factor_regression(factors, periods=12).row(0, named=True)
    coef, *_ = _reference(fund, factor_values)
    assert result["alpha"] == pytest.approx(coef[0] * 12)
    assert result["beta_smb"] == pytest.approx(coef[2])


def test_factor_named_like_an_asset(data, factors):
    """A factor sharing an asset's name does not collide with it."""
    result = data.stats.factor_regression(factors.rename({"smb": "fund"}))
    assert "beta_fund" in result.columns
    assert np.isfinite(result["beta_fund"][0])


def test_too_few_observations_give_nan(data, factors):
    """With no residual degrees of freedom every statistic is NaN."""
    row = data.stats.factor_regression(factors.head(4)).row(0, named=True)
    assert row["n_obs"] == 4
    assert all(np.isnan(v) for k, v in row.items() if k not in ("asset", "n_obs"))


def test_collinear_factors_give_nan(data, factors):
    """Perfectly collinear factors are not identified."""
    doubled = factors.with_columns((2 * pl.col("mkt")).alias("mkt2"))
    row = data.stats.factor_regression(doubled).row(0, named=True)
    assert np.isnan(row["beta_mkt"])
    assert np.isnan(row["r_squared"])


# ── Validation ───────────────────────────────────────────────────────────────


def test_no_numeric_columns_raises(data, dates):
    """A frame with only dates has nothing to regress on."""
    with pytest.raises(ValueError, match="no numeric factor columns"):
        data.stats.factor_regression(pl.DataFrame({"Date": dates}))


def test_several_date_columns_raise(data, factors):
    """The date to align on must be unambiguous."""
    with pytest.raises(ValueError, match="several date columns"):
        data.stats.factor_regression(factors.with_columns(pl.col("Date").alias("Date2")))


def test_dated_returns_need_dated_factors(data, factor_values):
    """Dated returns cannot be aligned with factors that have no dates."""
    with pytest.raises(ValueError, match="only the returns have a date column"):
        data.stats.factor_regression(pl.DataFrame({"mkt": factor_values[:, 0]}))


def test_dated_factors_need_dated_returns(fund, factors):
    """Date-free returns cannot be aligned with dated factors."""
    data = Data(returns=pl.DataFrame({"fund": fund}), index=pl.DataFrame({"idx": list(range(N))}))
    with pytest.raises(ValueError, match="only the factors have a date column"):
        data.stats.factor_regression(factors)


def test_positional_height_mismatch_raises(fund, factor_values):
    """Without dates the factors need one row per return."""
    data = Data(returns=pl.DataFrame({"fund": fund}), index=pl.DataFrame({"idx": list(range(N))}))
    with pytest.raises(ValueError, match="one row per return"):
        data.stats.factor_regression(pl.DataFrame({"mkt": factor_values[:10, 0]}))
