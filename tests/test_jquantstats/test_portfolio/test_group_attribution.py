"""Tests for group (Brinson-Fachler) attribution on Portfolio."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from jquantstats import Portfolio
from jquantstats._group_attribution import _carino_factor
from jquantstats.exceptions import RowCountMismatchError

ASSETS = ["A", "B", "C", "D"]
GROUPS = {"A": "tech", "B": "tech", "C": "energy", "D": "health"}
EFFECTS = ["allocation", "selection", "interaction"]


@pytest.fixture
def prices() -> pl.DataFrame:
    """Random-walk prices for four assets with a date column."""
    rng = np.random.default_rng(7)
    n = 250
    dates = [date(2021, 1, 1) + timedelta(days=i) for i in range(n)]
    return pl.DataFrame({"date": dates, **{a: 100 * np.exp(np.cumsum(0.01 * rng.standard_normal(n))) for a in ASSETS}})


@pytest.fixture
def positions(prices) -> pl.DataFrame:
    """Time-varying long/short cash positions, partly invested."""
    rng = np.random.default_rng(8)
    return prices.select("date", *[pl.Series(a, 1e5 * rng.uniform(-1, 4, prices.height)) for a in ASSETS])


@pytest.fixture
def benchmark(prices) -> pl.DataFrame:
    """Equal benchmark weights, with a date column that must be ignored."""
    return prices.select("date", *[pl.lit(0.25).alias(a) for a in ASSETS])


@pytest.fixture
def pf(prices, positions) -> Portfolio:
    """A fixed-notional portfolio."""
    return Portfolio(prices=prices, cashposition=positions, aum=1e6)


def _per_period_sums(frame: pl.DataFrame) -> pl.DataFrame:
    """Sum the long attribution frame over groups, per date."""
    exprs = [pl.col("contribution").sum()]
    if "allocation" in frame.columns:
        exprs += [
            pl.col("benchmark_contribution").sum(),
            pl.sum_horizontal(EFFECTS).sum().alias("active"),
            pl.col("weight").sum(),
            pl.col("benchmark_weight").sum(),
        ]
    return frame.group_by("date", maintain_order=True).agg(exprs)


# ── Hand-computed single period ──────────────────────────────────────────────


def test_textbook_example():
    """Two groups, one period, effects checked against a hand calculation."""
    prices = pl.DataFrame({"a": [100.0, 110.0], "b": [100.0, 95.0], "c": [100.0, 105.0]})
    positions = pl.DataFrame({"a": [600.0, 0.0], "b": [0.0, 0.0], "c": [400.0, 0.0]})
    bench = pl.DataFrame({"a": [0.5, 0.0], "b": [0.25, 0.0], "c": [0.25, 0.0]})
    pf = Portfolio(prices=prices, cashposition=positions, aum=1000.0)

    result = pf.group_attribution({"a": "X", "b": "Y", "c": "Y"}, bench)
    row = result.slice(3, 3)  # second period: X, Y, cash
    assert "date" not in result.columns
    assert row["group"].to_list() == ["X", "Y", "cash"]
    assert row["weight"].to_list() == pytest.approx([0.6, 0.4, 0.0])
    assert row["contribution"].to_list() == pytest.approx([0.06, 0.02, 0.0])
    assert row["benchmark_weight"].to_list() == pytest.approx([0.5, 0.5, 0.0])
    assert row["benchmark_contribution"].to_list() == pytest.approx([0.05, 0.0, 0.0])
    assert row["allocation"].to_list() == pytest.approx([0.005, 0.005, 0.0])
    assert row["selection"].to_list() == pytest.approx([0.0, 0.025, 0.0])
    assert row["interaction"].to_list() == pytest.approx([0.0, -0.005, 0.0])


def test_zero_weight_groups_use_fallback_returns():
    """A group only one side holds gets its whole effect as allocation (or interaction)."""
    prices = pl.DataFrame({"a": [100.0, 110.0], "b": [100.0, 90.0]})
    positions = pl.DataFrame({"a": [1000.0, 0.0], "b": [0.0, 0.0]})  # portfolio holds only X
    bench = pl.DataFrame({"a": [0.0, 0.0], "b": [1.0, 0.0]})  # benchmark holds only Y
    pf = Portfolio(prices=prices, cashposition=positions, aum=1000.0)

    row = pf.group_attribution({"a": "X", "b": "Y"}, bench).slice(3, 3)
    r_b = -0.1
    # X: benchmark weight 0 → r_b,X falls back to R_b, so allocation is 0 and
    # the whole effect is interaction = c_p - w_p·R_b.
    assert row["allocation"][0] == pytest.approx(0.0)
    assert row["selection"][0] == pytest.approx(0.0)
    assert row["interaction"][0] == pytest.approx(0.1 - 1.0 * r_b)
    # Y: portfolio weight 0 → r_p,Y falls back to r_b,Y; pure allocation.
    assert row["allocation"][1] == pytest.approx(-1.0 * (-0.1 - r_b))
    assert row["selection"][1] == pytest.approx(0.0)
    assert row["interaction"][1] == pytest.approx(0.0)
    assert row.select(pl.sum_horizontal(EFFECTS)).to_series().sum() == pytest.approx(0.1 - r_b)


# ── Identities on a realistic book ───────────────────────────────────────────


def test_contributions_sum_to_returns(pf):
    """Without a benchmark, group contributions on each row sum to the portfolio return."""
    result = pf.group_attribution(GROUPS)
    assert result.columns == ["date", "group", "weight", "contribution"]
    assert result.height == pf.prices.height * 4  # three groups + cash
    sums = _per_period_sums(result)
    np.testing.assert_allclose(sums["contribution"], pf.returns["returns"], atol=1e-15)


def test_effects_sum_to_active_return(pf, benchmark):
    """Allocation + selection + interaction equals portfolio minus benchmark return, per row."""
    sums = _per_period_sums(pf.group_attribution(GROUPS, benchmark))
    np.testing.assert_allclose(sums["contribution"], pf.returns["returns"], atol=1e-15)
    np.testing.assert_allclose(sums["active"], sums["contribution"] - sums["benchmark_contribution"], atol=1e-15)
    np.testing.assert_allclose(sums["weight"], 1.0)
    np.testing.assert_allclose(sums["benchmark_weight"], 1.0)


def test_benchmark_contribution_uses_asset_returns(pf, benchmark, prices):
    """The benchmark return is the lagged benchmark weights times the asset returns."""
    sums = _per_period_sums(pf.group_attribution(GROUPS, benchmark))
    expected = prices.select(pl.mean_horizontal(pl.col(a).pct_change() for a in ASSETS).fill_null(0.0))
    np.testing.assert_allclose(sums["benchmark_contribution"].to_numpy()[1:], expected.to_series().to_numpy()[1:])


def test_realized_costs_land_in_groups(prices):
    """With trading costs from from_weights, contributions still sum to the net return."""
    weights = prices.select("date", *[pl.lit(0.2).alias(a) for a in ASSETS])
    pf = Portfolio.from_weights(prices, weights, aum=1e6, cost_bps=10.0)
    sums = _per_period_sums(pf.group_attribution(GROUPS))
    np.testing.assert_allclose(sums["contribution"], pf.returns["returns"], atol=1e-14)


def test_missing_benchmark_assets_get_zero_weight(pf, prices):
    """Assets absent from benchmark_weights are held at zero weight."""
    bench = prices.select("date", pl.lit(1.0).alias("A"))
    result = pf.group_attribution(GROUPS, bench).filter(pl.col("date") > prices["date"][0])
    by_group = result.group_by("group").agg(pl.col("benchmark_weight").mean())
    weights = dict(zip(by_group["group"], by_group["benchmark_weight"], strict=True))
    assert weights == pytest.approx({"tech": 1.0, "energy": 0.0, "health": 0.0, "cash": 0.0})


def test_extra_mapping_keys_are_ignored(pf):
    """A universe-wide mapping with assets the portfolio does not hold is fine."""
    result = pf.group_attribution({**GROUPS, "ZZZ": "other"})
    assert "other" not in result["group"].to_list()


def test_non_finite_asset_returns_are_zeroed():
    """A zero price gives an infinite return, which is treated as zero like in profits."""
    prices = pl.DataFrame({"a": [0.0, 100.0, 110.0], "b": [100.0, 100.0, 100.0]})
    positions = pl.DataFrame({"a": [0.0, 0.0, 0.0], "b": [500.0, 500.0, 500.0]})
    bench = pl.DataFrame({"a": [0.5, 0.5, 0.5], "b": [0.5, 0.5, 0.5]})
    pf = Portfolio(prices=prices, cashposition=positions, aum=1000.0)
    result = pf.group_attribution({"a": "X", "b": "Y"}, bench)
    assert np.isfinite(result.select(EFFECTS).to_numpy()).all()


# ── Summary and linking ──────────────────────────────────────────────────────


def test_summary_arithmetic_matches_nav(pf, benchmark):
    """For a fixed-notional book, summed contributions equal total profit over AUM."""
    summary = pf.group_attribution_summary(GROUPS, benchmark)
    assert summary["group"].to_list() == ["tech", "energy", "health", "cash"]
    nav = pf.nav_accumulated["NAV_accumulated"]
    assert summary["contribution"].sum() == pytest.approx((nav[-1] - pf.aum) / pf.aum)
    per_period = pf.group_attribution(GROUPS, benchmark)
    active = per_period.select(pl.sum_horizontal(EFFECTS)).to_series().sum()
    assert summary.select(pl.sum_horizontal(EFFECTS)).to_series().sum() == pytest.approx(active)
    mean_weight = per_period.filter(pl.col("group") == "tech")["weight"].mean()
    assert summary["weight"][0] == pytest.approx(mean_weight)


def test_summary_carino_links_to_compounded_returns(pf, benchmark):
    """Carino-linked figures add up to the compounded portfolio and active returns."""
    summary = pf.group_attribution_summary(GROUPS, benchmark, linking="carino")
    sums = _per_period_sums(pf.group_attribution(GROUPS, benchmark))
    total_p = float(np.prod(1 + sums["contribution"].to_numpy()) - 1)
    total_b = float(np.prod(1 + sums["benchmark_contribution"].to_numpy()) - 1)
    assert summary["contribution"].sum() == pytest.approx(total_p)
    assert summary["benchmark_contribution"].sum() == pytest.approx(total_b)
    assert summary.select(pl.sum_horizontal(EFFECTS)).to_series().sum() == pytest.approx(total_p - total_b)


def test_summary_auto_follows_compounding(prices, positions):
    """linking='auto' is Carino for a compounding book and arithmetic otherwise."""
    fixed = Portfolio(prices=prices, cashposition=positions, aum=1e6)
    compounding = Portfolio(prices=prices, cashposition=positions, aum=1e6, compounding=True)
    assert fixed.group_attribution_summary(GROUPS).equals(fixed.group_attribution_summary(GROUPS, linking="arithmetic"))
    auto = compounding.group_attribution_summary(GROUPS)
    assert auto.equals(compounding.group_attribution_summary(GROUPS, linking="carino"))
    nav = compounding.nav_accumulated["NAV_accumulated"]
    assert auto["contribution"].sum() == pytest.approx(nav[-1] / compounding.aum - 1)


def test_carino_factor_limit():
    """Where the two returns coincide the factor is its limit 1 / (1 + r)."""
    assert float(_carino_factor(0.05, 0.05)) == pytest.approx(1 / 1.05)
    assert float(_carino_factor(0.1, 0.0)) == pytest.approx(np.log(1.1) / 0.1)


# ── Validation ───────────────────────────────────────────────────────────────


def test_missing_group_raises(pf):
    """Every asset needs a group."""
    with pytest.raises(ValueError, match=r"no group given for assets: \['D'\]"):
        pf.group_attribution({k: v for k, v in GROUPS.items() if k != "D"})


def test_cash_group_name_is_reserved(pf):
    """'cash' is the implicit remainder group."""
    with pytest.raises(ValueError, match="reserved"):
        pf.group_attribution({**GROUPS, "D": "cash"})


def test_benchmark_height_mismatch_raises(pf, benchmark):
    """Without dates, benchmark weights need one row per price."""
    with pytest.raises(RowCountMismatchError, match="benchmark_weights"):
        pf.group_attribution(GROUPS, benchmark.head(10).select(pl.exclude("date")))


def test_benchmark_unknown_column_raises(pf, benchmark):
    """Benchmark columns must be portfolio assets."""
    with pytest.raises(ValueError, match=r"not portfolio assets: \['E'\]"):
        pf.group_attribution(GROUPS, benchmark.with_columns(pl.lit(0.0).alias("E")))


def test_invalid_linking_raises(pf):
    """Only the documented linking methods are accepted."""
    with pytest.raises(ValueError, match="linking"):
        pf.group_attribution_summary(GROUPS, linking="geometric")  # type: ignore[arg-type]


# ── Plot ─────────────────────────────────────────────────────────────────────


def test_plot_plotly_with_benchmark(pf, benchmark):
    """With a benchmark the chart has four panels, one bar per group in each."""
    fig = pf.plots.group_attribution_plot(GROUPS, benchmark)
    assert [t.name for t in fig.data] == [
        "Contribution to return",
        "Allocation effect",
        "Selection effect",
        "Interaction effect",
    ]
    assert all(list(t.x) == ["tech", "energy", "health", "cash"] for t in fig.data)


def test_plot_plotly_contributions_only(pf):
    """Without a benchmark only the contribution panel is drawn."""
    fig = pf.plots.group_attribution_plot(GROUPS)
    assert len(fig.data) == 1
    summary = pf.group_attribution_summary(GROUPS)
    np.testing.assert_allclose(fig.data[0].y, summary["contribution"].to_numpy())


def test_plot_snaps_float_noise(prices):
    """Effects that are zero up to rounding are drawn as exactly zero."""
    positions = prices.select("date", *[pl.lit(2.5e5).alias(a) for a in ASSETS])
    pf = Portfolio(prices=prices, cashposition=positions, aum=1e6)
    bench = prices.select("date", *[pl.lit(0.25).alias(a) for a in ASSETS])
    fig = pf.plots.group_attribution_plot(GROUPS, bench)
    # Identical weights: every allocation, selection and interaction is zero.
    for trace in fig.data[1:]:
        assert list(trace.y) == [0.0] * 4


def test_plot_matplotlib_category_axis(pf, benchmark):
    """The matplotlib backend draws category labels on the x-axis."""
    pytest.importorskip("matplotlib")
    fig = pf.plots.group_attribution_plot(GROUPS, benchmark, backend="matplotlib")
    labels = [t.get_text() for t in fig.axes[-1].get_xticklabels()]
    assert labels == ["tech", "energy", "health", "cash"]
