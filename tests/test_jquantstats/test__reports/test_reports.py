"""Tests for the reports module functionality."""

import logging
import math
from datetime import date, timedelta

import numpy as np
import plotly.graph_objects as go
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from jquantstats import Data
from jquantstats._reports._formatting import _env, _fmt, _is_finite
from jquantstats._reports._html import (
    _drawdowns_section_html,
    _metrics_table_html,
    _try_plotly_div,
)
from jquantstats._reports._metrics import (
    _add_drawdown_rows,
    _add_full_mode_rows,
    _add_overview_rows,
    _add_recent_returns_rows,
    _add_risk_adjusted_rows,
    _add_trading_rows,
    _build_metrics_df,
    _cagr_since,
    _comp_since,
    _cutoff_months,
    _pct,
    _safe,
)
from jquantstats.exceptions import NoBenchmarkError

# ── Module-level helper unit tests ────────────────────────────────────────────


# ── _cutoff_months ────────────────────────────────────────────────────────────


def test_cutoff_months_basic():
    """Subtracting months stays in same year."""
    today = date(2024, 6, 15)
    assert _cutoff_months(today, 3) == date(2024, 3, 15)


def test_cutoff_months_crosses_year_boundary():
    """Subtracting months crossing year boundary wraps correctly."""
    today = date(2024, 2, 10)
    assert _cutoff_months(today, 3) == date(2023, 11, 10)


def test_cutoff_months_clamps_to_month_end():
    """Day is clamped when target month has fewer days."""
    today = date(2024, 3, 31)
    # 1 month back is Feb 2024 which has only 29 days
    assert _cutoff_months(today, 1) == date(2024, 2, 29)


# ── _add_*_rows helpers ───────────────────────────────────────────────────────


def _make_stub_stats(**method_returns: dict) -> object:
    """Return a stats-like stub where each kwarg is a callable returning its value."""

    class _Stub:
        """Minimal stats-like stub populated by setattr."""

    stub = _Stub()
    for name, retval in method_returns.items():
        setattr(stub, name, lambda rv=retval, **_kw: rv)
    return stub


def test_add_overview_rows_appends_three_rows():
    """_add_overview_rows appends exactly three labelled rows."""
    s = _make_stub_stats(exposure={}, comp={}, cagr={})
    rows: list = []
    _add_overview_rows(rows, s, 252.0)
    labels = [r[0] for r in rows]
    assert labels == ["Time in Market", "Cumulative Return", "CAGR"]


def test_add_risk_adjusted_rows_appends_five_rows():
    """_add_risk_adjusted_rows appends exactly five labelled rows."""
    s = _make_stub_stats(
        sharpe={},
        probabilistic_sharpe_ratio={},
        sortino={},
        adjusted_sortino={},
        omega={},
    )
    rows: list = []
    _add_risk_adjusted_rows(rows, s, 252.0)
    labels = [r[0] for r in rows]
    assert labels == ["Sharpe", "Prob. Sharpe Ratio", "Sortino", "Sortino / √2", "Omega"]


def test_add_drawdown_rows_appends_six_rows():
    """_add_drawdown_rows appends exactly six labelled rows."""
    s = _make_stub_stats(
        max_drawdown={},
        max_drawdown_duration={},
        avg_drawdown={},
        recovery_factor={},
        ulcer_index={},
        serenity_index={},
    )
    rows: list = []
    _add_drawdown_rows(rows, s, 0.0)
    labels = [r[0] for r in rows]
    assert labels == [
        "Max Drawdown",
        "Max DD Duration",
        "Avg Underwater Drawdown",
        "Recovery Factor",
        "Ulcer Index",
        "Serenity Index",
    ]


def test_add_trading_rows_appends_nine_rows():
    """_add_trading_rows appends exactly nine labelled rows."""
    s = _make_stub_stats(
        gain_to_pain_ratio={},
        payoff_ratio={},
        profit_factor={},
        common_sense_ratio={},
        cpc_index={},
        tail_ratio={},
        outlier_win_ratio={},
        outlier_loss_ratio={},
    )
    rows: list = []
    _add_trading_rows(rows, s)
    labels = [r[0] for r in rows]
    assert labels == [
        "Gain/Pain Ratio",
        "Gain/Pain (1M)",
        "Payoff Ratio",
        "Profit Factor",
        "Common Sense Ratio",
        "CPC Index",
        "Tail Ratio",
        "Outlier Win Ratio",
        "Outlier Loss Ratio",
    ]


def test_add_recent_returns_rows_appends_eight_rows():
    """_add_recent_returns_rows appends exactly eight labelled rows."""
    df = pl.DataFrame({"Date": [date(2023, 1, d) for d in range(1, 6)], "ret": [0.01] * 5}).with_columns(
        pl.col("Date").cast(pl.Date)
    )
    s = _make_stub_stats(cagr={"ret": 0.05})
    rows: list = []
    _add_recent_returns_rows(rows, df, "Date", ["ret"], {"ret": 252.0}, 252.0, s)
    labels = [r[0] for r in rows]
    assert labels == ["MTD", "3M", "6M", "YTD", "1Y", "3Y (ann.)", "5Y (ann.)", "All-time (ann.)"]


# ── _build_metrics_df ─────────────────────────────────────────────────────────


def test_build_metrics_df_basic():
    """_build_metrics_df builds a DataFrame with a Metric column."""
    rows = [("Sharpe", {"AAPL": 1.5}), ("Sortino", {"AAPL": 2.0})]
    df = _build_metrics_df(rows)
    assert "Metric" in df.columns
    assert "AAPL" in df.columns
    assert df["Metric"].to_list() == ["Sharpe", "Sortino"]


def test_build_metrics_df_preserves_asset_order():
    """Assets appear in the order they are first encountered."""
    rows = [("A", {"X": 1.0, "Y": 2.0}), ("B", {"Y": 3.0, "Z": 4.0})]
    df = _build_metrics_df(rows)
    assert df.columns == ["Metric", "X", "Y", "Z"]


def test_build_metrics_df_missing_asset_is_none():
    """Assets absent from a row map to None in that row."""
    rows = [("A", {"X": 1.0}), ("B", {"Y": 2.0})]
    df = _build_metrics_df(rows)
    assert df.filter(pl.col("Metric") == "A")["Y"][0] is None


def test_is_finite_accepts_int():
    """Integer values are finite."""
    assert _is_finite(1)


def test_is_finite_accepts_float():
    """Normal float values are finite."""
    assert _is_finite(0.5)


def test_is_finite_rejects_nan():
    """NaN is not finite."""
    assert not _is_finite(float("nan"))


def test_is_finite_rejects_inf():
    """Infinity is not finite."""
    assert not _is_finite(float("inf"))


def test_is_finite_rejects_non_numeric():
    """Non-numeric types are not finite."""
    assert not _is_finite("hello")
    assert not _is_finite(None)


def test_fmt_returns_na_for_nan():
    """Non-finite values produce 'N/A'."""
    assert _fmt(float("nan")) == "N/A"
    assert _fmt(float("inf")) == "N/A"
    assert _fmt("text") == "N/A"


def test_fmt_formats_finite_value():
    """Finite values are formatted with the given format string."""
    assert _fmt(1.2345) == "1.2345"
    assert _fmt(0.5, ".2%", "") == "50.00%"
    assert _fmt(7.0, ".1f", "x") == "7.0x"


def test_pct_multiplies_finite_values():
    """_pct multiplies finite values by 100."""
    result = _pct({"a": 0.1, "b": float("nan")})
    assert result["a"] == pytest.approx(10.0)
    assert math.isnan(result["b"])


def test_comp_since_empty_window():
    """Empty window after filtering returns nan."""
    df = pl.DataFrame({"Date": [date(2023, 1, 1)], "ret": [0.01]}).with_columns(pl.col("Date").cast(pl.Date))
    # cutoff beyond the data range → empty filter
    result = _comp_since(df, "Date", ["ret"], date(2025, 1, 1))
    assert math.isnan(result["ret"])


def test_cagr_since_single_observation():
    """Fewer than 2 observations returns nan."""
    df = pl.DataFrame({"Date": [date(2023, 1, 1)], "ret": [0.01]}).with_columns(pl.col("Date").cast(pl.Date))
    result = _cagr_since(df, "Date", ["ret"], date(2023, 1, 1), {"ret": 252})
    assert math.isnan(result["ret"])


def test_cagr_since_negative_total_return_is_negative():
    """A losing asset reports a negative annualised return (regression).

    A constant daily loss compounding to exactly -50% over one year of 252
    observations must produce a CAGR of -50%, not +50%.
    """
    n = 252
    daily = 0.5 ** (1.0 / n) - 1.0  # compounds to exactly -50% over n periods
    days = [date(2023, 1, 1) + timedelta(days=i) for i in range(n)]
    df = pl.DataFrame({"Date": days, "ret": [daily] * n})
    result = _cagr_since(df, "Date", ["ret"], date(2023, 1, 1), {"ret": 252})
    assert result["ret"] == pytest.approx(-0.5)


def test_metrics_table_html_contains_table_tag():
    """_metrics_table_html returns an HTML table string."""
    df = pl.DataFrame({"Metric": ["Sharpe", "Sortino"], "AAPL": [1.5, 2.0]})
    html = _metrics_table_html(df)
    assert "<table" in html
    assert "Sharpe" in html
    assert "Sortino" in html


def test_metrics_table_html_section_headers():
    """Known metrics are grouped under their section headers."""
    df = pl.DataFrame({"Metric": ["Sharpe"], "A": [1.0]})
    html = _metrics_table_html(df)
    assert "Risk-Adjusted Ratios" in html


def test_metrics_table_html_unrecognised_float_metric():
    """Metrics not in any section are still rendered as float cells."""
    df = pl.DataFrame({"Metric": ["Unknown Metric"], "A": [3.14]})
    html = _metrics_table_html(df)
    assert "Unknown Metric" in html


def test_metrics_table_html_unrecognised_string_metric():
    """Metrics with string values in unrecognised rows are rendered as-is."""
    df = pl.DataFrame({"Metric": ["Label"], "A": ["some text"]})
    html = _metrics_table_html(df)
    assert "some text" in html


def test_metrics_table_html_pct_metrics_not_double_multiplied():
    """Pre-multiplied percentage values must not be multiplied again by .2% format.

    Values in _PCT_METRICS rows arrive pre-multiplied by 100 (via _pct()).
    The HTML table must display e.g. 15.00% not 1500.00%.
    """
    # Simulate a pre-multiplied value of 15.0 (represents 15%)
    df = pl.DataFrame({"Metric": ["Max Drawdown"], "A": [-15.0]})
    html = _metrics_table_html(df)
    assert "-15.00%" in html
    assert "-1500" not in html


def test_metrics_table_html_win_rate_pct_format():
    """Win Rate pre-multiplied value is formatted correctly as a percentage."""
    # Win rate of 65% arrives as 65.0 after _pct()
    df = pl.DataFrame({"Metric": ["Win Rate"], "A": [65.0]})
    html = _metrics_table_html(df)
    assert "65.00%" in html
    assert "6500" not in html


def test_drawdowns_section_html_no_stats_attr():
    """Returns fallback message when data has no 'stats' attribute."""

    class _NoStats:
        """Stub with no stats attribute."""

    html = _drawdowns_section_html(_NoStats(), ["X"])
    assert "No drawdown data available" in html


def test_drawdowns_section_html_stats_raises(caplog):
    """Returns the fallback and logs the traceback when drawdown_details() raises."""

    class _BadStats:
        """Stats stub whose drawdown_details always raises."""

        def drawdown_details(self) -> dict:
            """Raise unconditionally."""
            raise RuntimeError("boom")

    class _FakeData:
        """Stub Data wrapping a BadStats."""

        stats = _BadStats()

    html = _drawdowns_section_html(_FakeData(), ["X"])
    assert "unavailable" in html
    assert "RuntimeError: boom" in caplog.text


def test_drawdowns_section_html_empty_dataframe():
    """Empty DataFrame per asset shows 'No drawdown periods found'."""

    class _EmptyStats:
        """Stats stub that returns an empty drawdown DataFrame."""

        def drawdown_details(self) -> dict:
            """Return empty DataFrame for asset."""
            return {"X": pl.DataFrame()}

    class _FakeData:
        """Stub Data wrapping an EmptyStats."""

        stats = _EmptyStats()

    html = _drawdowns_section_html(_FakeData(), ["X"])
    assert "No drawdown periods found" in html


def test_drawdowns_section_html_with_real_data(data):
    """Renders an HTML table when real drawdown data is present."""
    assets = list(data.returns.columns)
    html = _drawdowns_section_html(data, assets)
    assert "<table" in html


def test_try_plotly_div_with_valid_figure():
    """Returns a non-empty HTML div for a valid Plotly figure."""
    fig = go.Figure(go.Scatter(x=[1, 2], y=[3, 4]))
    result = _try_plotly_div(fig)
    assert isinstance(result, str)
    assert len(result) > 0


def test_try_plotly_div_with_cdn():
    """include_cdn=True embeds the Plotly JS CDN script."""
    fig = go.Figure()
    result = _try_plotly_div(fig, include_cdn=True)
    assert "plotly" in result.lower()


def test_try_plotly_div_with_invalid_object(caplog):
    """Returns an empty string and logs the traceback when conversion fails."""
    result = _try_plotly_div("not a figure")
    assert result == ""
    assert "Could not convert str to a chart" in caplog.text
    assert caplog.records[0].exc_info is not None


@pytest.mark.parametrize("error", [NoBenchmarkError(), ZeroDivisionError("division by zero")])
def test_safe_is_silent_when_a_metric_is_unavailable(caplog, error):
    """A missing benchmark or a zero denominator blanks the row without logging."""

    def metric() -> dict[str, float]:
        """Raise the expected error."""
        raise error

    assert _safe(metric) == {}
    assert not caplog.records


def test_safe_logs_unexpected_errors(caplog):
    """A bug in a metric blanks its row but is logged by name, with its traceback."""

    def broken_metric() -> dict[str, float]:
        """Simulate a genuine bug."""
        raise TypeError("boom")

    assert _safe(broken_metric) == {}
    (record,) = caplog.records
    assert record.levelno == logging.ERROR
    assert "broken_metric" in record.getMessage()
    assert "TypeError: boom" in caplog.text


@pytest.mark.parametrize("fixture", ["data", "data_no_benchmark"])
def test_full_metrics_table_logs_no_errors(request, caplog, fixture):
    """No row of the full table is blank because of a hidden bug."""
    df = request.getfixturevalue(fixture).reports.metrics(mode="full")
    assert not caplog.records
    monthly = df.filter(pl.col("Metric") == "Gain/Pain (1M)")
    assert _is_finite(monthly["AAPL"].item())


def test_data_report_template_structure():
    """The Data report template renders its landmarks and passes pre-rendered fragments through."""
    html = _env.get_template("data_report.html").render(
        title="My Report",
        period_info="2023 → 2024",
        assets_str="AAPL",
        metrics_html="<table/>",
        drawdowns_html="<dd/>",
        charts_html="<div/>",
        footer_date="2024-01-01",
    )
    assert "<!DOCTYPE html>" in html
    assert "My Report" in html
    assert "2023 → 2024" in html
    assert "AAPL" in html
    assert "Generated by jquantstats · 2024-01-01" in html
    for fragment in ("<table/>", "<dd/>", "<div/>"):
        assert fragment in html


# ── Reports fixture & snapshot test ──────────────────────────────────────────


@pytest.fixture
def reports(data):
    """Fixture that returns the reports property of the data fixture.

    Args:
        data: The data fixture containing a Data object.

    Returns:
        Reports: The reports property of the data fixture.

    """
    return data.reports


@pytest.fixture
def metrics(resource_dir):
    """Fixture that returns the metrics CSV file as a DataFrame.

    Args:
        resource_dir: The resource_dir fixture containing the path to the resources directory.

    Returns:
        pl.DataFrame: A DataFrame containing the metrics data.

    """
    return pl.read_csv(resource_dir / "metrics.csv")


def test_metric(reports, metrics):
    """Tests that the metrics method returns the correct metrics.

    Args:
        reports: The reports fixture containing a Reports object.
        metrics: The metrics fixture containing the expected metrics.

    Verifies:
        The metrics method returns a DataFrame that matches the expected metrics.

    """
    # reports.metrics().write_csv("metrics.csv")
    assert_frame_equal(metrics, reports.metrics(periods_per_year=252))


# ── metrics() risk-free rate ──────────────────────────────────────────────────

_RF_ROWS = {
    "Sharpe",
    "Prob. Sharpe Ratio",
    "Sortino",
    "Sortino / √2",
    "Omega",
    "Serenity Index",
    "Smart Sharpe",
    "Smart Sortino",
    "Smart Sortino / √2",
    "Ulcer Performance Index",
    "Treynor Ratio",
}


def test_metrics_rf_expected_ratios():
    """A nonzero rf lowers the ratios to the values of the excess returns (issue #1080)."""
    returns = pl.DataFrame(
        {
            "Date": [date(2024, 1, 1) + timedelta(days=i) for i in range(252)],
            "strategy": [0.010, -0.009] * 126,
        }
    )
    df = Data.from_returns(returns=returns).reports.metrics(rf=0.05, periods_per_year=252)
    values = dict(zip(df["Metric"], df["strategy"], strict=True))
    assert values["Sharpe"] == pytest.approx(0.511, abs=5e-4)
    assert values["Sortino"] == pytest.approx(0.748, abs=5e-4)
    assert values["Omega"] == pytest.approx(1.067, abs=5e-4)


def test_metrics_rf_changes_exactly_the_ratio_rows(reports):
    """Rf moves every ratio row and leaves every other row alone."""
    base = reports.metrics(mode="full")
    adjusted = reports.metrics(mode="full", rf=0.05)
    changed = {
        old[0]
        for old, new in zip(base.iter_rows(), adjusted.iter_rows(), strict=True)
        if not all(
            a == b or (a is not None and a == pytest.approx(b, rel=1e-9, nan_ok=True))
            for a, b in zip(old[1:], new[1:], strict=True)
        )
    }
    assert changed == _RF_ROWS


def test_full_report_uses_rf(reports):
    """full() passes rf on to its metrics table."""
    expected = _metrics_table_html(reports.metrics(mode="full", rf=0.05))
    assert expected in reports.full(rf=0.05)
    assert expected not in reports.full()


# ── metrics() full mode ───────────────────────────────────────────────────────


def test_metrics_full_mode_returns_dataframe(reports):
    """metrics(mode='full') returns a non-empty DataFrame."""
    df = reports.metrics(mode="full")
    assert isinstance(df, pl.DataFrame)
    assert len(df) > 0


def test_metrics_full_mode_includes_extended_metrics(reports):
    """Full mode includes metrics absent from basic mode."""
    basic_labels = set(reports.metrics(mode="basic")["Metric"].to_list())
    full_labels = set(reports.metrics(mode="full")["Metric"].to_list())
    extended = full_labels - basic_labels
    # Smart Ratios, Risk, Averages, etc. should appear only in full mode
    assert len(extended) > 0
    assert "Volatility (ann.)" in extended or "Smart Sharpe" in extended


def test_metrics_full_mode_has_benchmark_greeks(reports):
    """Full mode includes Beta and Alpha when benchmark is present."""
    df = reports.metrics(mode="full")
    labels = df["Metric"].to_list()
    assert "Beta" in labels
    assert "Alpha" in labels


def test_metrics_full_mode_has_tail_risk(reports):
    """Full mode includes tail-risk metrics."""
    df = reports.metrics(mode="full")
    labels = df["Metric"].to_list()
    assert "Daily VaR" in labels
    assert "Expected Shortfall (cVaR)" in labels


def test_metrics_full_mode_has_streaks_and_best_worst(reports):
    """Full mode includes streak and best/worst metrics."""
    df = reports.metrics(mode="full")
    labels = df["Metric"].to_list()
    assert "Max Consecutive Wins" in labels
    assert "Best Day" in labels
    assert "Worst Day" in labels


# ── full() HTML report ────────────────────────────────────────────────────────


def test_full_returns_string(reports):
    """full() returns a non-empty string."""
    html = reports.full()
    assert isinstance(html, str)
    assert len(html) > 0


def test_full_is_valid_html_document(reports):
    """full() output starts with a proper HTML document declaration."""
    html = reports.full()
    assert "<!DOCTYPE html>" in html
    assert "<html" in html
    assert "</html>" in html


def test_full_contains_title(reports):
    """Custom title appears in the generated HTML."""
    html = reports.full(title="My Custom Report")
    assert "My Custom Report" in html


def test_full_contains_performance_metrics_section(reports):
    """Performance Metrics section is present in the report."""
    html = reports.full()
    assert "Performance Metrics" in html


def test_full_contains_drawdown_section(reports):
    """Worst drawdown section is present in the report."""
    html = reports.full()
    assert "Worst 5 Drawdown Periods" in html


def test_full_contains_charts_section(reports):
    """Charts section is present in the report."""
    html = reports.full()
    assert "Charts" in html


def test_full_contains_period_info(reports):
    """Period information (start → end) appears in the report header."""
    html = reports.full()
    assert "→" in html


def test_full_embeds_plotly(reports):
    """At least one Plotly chart div is embedded in the report."""
    html = reports.full()
    assert "plotly" in html.lower()


# ── Edge-case coverage for full-mode exception paths ─────────────────────────


def test_metrics_full_mode_greeks_raises(data):
    """metrics(mode='full') skips Beta/Alpha gracefully when greeks() raises."""
    from jquantstats._reports._data import Reports

    class _StatsProxy:
        """Proxy that delegates all stat calls except greeks()."""

        def __init__(self, real: object) -> None:
            """Wrap a real Stats object."""
            self._real = real

        def __getattr__(self, name: str) -> object:
            """Delegate to the wrapped Stats object."""
            return getattr(self._real, name)

        def greeks(self, periods_per_year: float | None = None) -> dict:
            """Always raise to simulate missing benchmark."""
            raise AttributeError("no benchmark")  # noqa: TRY003

    class _DataProxy:
        """Proxy that replaces stats with the failing greeks proxy."""

        def __init__(self, real: object) -> None:
            """Wrap a real Data object."""
            self._real = real

        def __getattr__(self, name: str) -> object:
            """Delegate to the wrapped Data object."""
            return getattr(self._real, name)

        @property
        def stats(self) -> _StatsProxy:
            """Return a Stats proxy with greeks() overridden."""
            return _StatsProxy(self._real.stats)

        @property
        def all(self) -> pl.DataFrame:
            """Forward the all DataFrame."""
            return self._real.all  # type: ignore[union-attr]

    reports_proxy = Reports(data=_DataProxy(data))  # type: ignore[arg-type]
    df = reports_proxy.metrics(mode="full")
    labels = df["Metric"].to_list()
    assert "R²" in labels
    assert "Beta" not in labels


def test_metrics_full_mode_correlation_raises(data):
    """Full mode handles correlation failure gracefully."""
    from jquantstats._reports._data import Reports

    class _DataProxy:
        """Proxy that removes benchmark column from 'all' to break correlation."""

        def __init__(self, real: object) -> None:
            """Wrap a real Data object."""
            self._real = real

        def __getattr__(self, name: str) -> object:
            """Delegate to the wrapped Data object."""
            return getattr(self._real, name)

        @property
        def stats(self) -> object:
            """Forward the stats object."""
            return self._real.stats  # type: ignore[union-attr]

        @property
        def all(self) -> pl.DataFrame:
            """Return all DataFrame without benchmark column to break pl.corr."""
            real_all: pl.DataFrame = self._real.all  # type: ignore[union-attr]
            # Drop the benchmark column so selecting it later raises
            return real_all.select(["date", "AAPL", "META"])

        @property
        def benchmark(self) -> pl.DataFrame:
            """Still return benchmark so the correlation block is entered."""
            return self._real.benchmark  # type: ignore[union-attr]

    reports_proxy = Reports(data=_DataProxy(data))  # type: ignore[arg-type]
    df = reports_proxy.metrics(mode="full")
    # Correlation row is absent but R² is still computed
    assert "R²" in df["Metric"].to_list()
    assert "Correlation" not in df["Metric"].to_list()


def test_metrics_full_mode_no_benchmark_omits_benchmark_rows(data_no_benchmark):
    """Full mode omits Beta/Alpha/Correlation when no benchmark is configured.

    This is the legitimate degenerate-input path the narrowed except blocks must
    keep tolerating: ``greeks()`` raises ``AttributeError`` and the correlation
    block is skipped because no benchmark is present.
    """
    df = data_no_benchmark.reports.metrics(mode="full")
    labels = df["Metric"].to_list()
    assert "Beta" not in labels
    assert "Alpha" not in labels
    assert "Correlation" not in labels
    # Non-benchmark rows are still computed.
    assert "R²" in labels


def test_full_mode_unexpected_greeks_error_propagates(data):
    """An unexpected error in the greeks block now propagates, not silently swallowed."""

    class _BoomStats:
        """Stats proxy whose greeks() raises an unexpected error."""

        def __init__(self, real: object) -> None:
            """Wrap a real Stats object."""
            self._real = real

        def __getattr__(self, name: str) -> object:
            """Delegate every other attribute to the wrapped Stats object."""
            return getattr(self._real, name)

        def greeks(self, periods_per_year: float | None = None) -> dict:
            """Simulate a genuine bug in the beta/alpha computation."""
            raise ValueError("boom")

    rows: list = []
    with pytest.raises(ValueError, match="boom"):
        _add_full_mode_rows(
            rows,
            _BoomStats(data.stats),
            data.stats,
            0.0,
            float(data._periods_per_year),
            data,
            data.all,
            "Date",
            ["AAPL", "META"],
        )


def test_full_mode_unexpected_correlation_error_propagates(data):
    """An unexpected error in the correlation block now propagates, not silently swallowed."""

    class _BoomBenchmark:
        """Benchmark proxy whose column access raises an unexpected error."""

        @property
        def columns(self) -> list[str]:
            """Simulate a genuine bug while resolving the benchmark column."""
            raise RuntimeError("boom")

    class _DataProxy:
        """Data proxy that returns a benchmark whose column access blows up."""

        def __init__(self, real: object) -> None:
            """Wrap a real Data object."""
            self._real = real

        def __getattr__(self, name: str) -> object:
            """Delegate every other attribute to the wrapped Data object."""
            return getattr(self._real, name)

        @property
        def benchmark(self) -> _BoomBenchmark:
            """Return the exploding benchmark proxy."""
            return _BoomBenchmark()

    rows: list = []
    # greeks() succeeds on the real stats (benchmark present), so we only reach
    # the correlation block, where the RuntimeError must propagate.
    with pytest.raises(RuntimeError, match="boom"):
        _add_full_mode_rows(
            rows,
            data.stats,
            data.stats,
            0.0,
            float(data._periods_per_year),
            _DataProxy(data),
            data.all,
            "Date",
            ["AAPL", "META"],
        )


def test_full_skips_missing_plot_method(data):
    """full() skips chart methods that are absent on the plots object."""
    from jquantstats._reports._data import Reports

    class _PlotsProxy:
        """Plots proxy that hides histogram to exercise the fn-is-None branch."""

        def __init__(self, real: object) -> None:
            """Wrap a real Plots object."""
            self._real = real

        def __getattr__(self, name: str) -> object:
            """Delegate all methods except histogram."""
            if name == "histogram":
                raise AttributeError(name)
            return getattr(self._real, name)

    class _DataProxy:
        """Proxy that swaps in the limited plots object."""

        def __init__(self, real: object) -> None:
            """Wrap a real Data object."""
            self._real = real

        def __getattr__(self, name: str) -> object:
            """Delegate to the wrapped Data object."""
            return getattr(self._real, name)

        @property
        def stats(self) -> object:
            """Forward the stats object."""
            return self._real.stats  # type: ignore[union-attr]

        @property
        def all(self) -> pl.DataFrame:
            """Forward the all DataFrame."""
            return self._real.all  # type: ignore[union-attr]

        @property
        def plots(self) -> _PlotsProxy:
            """Return a Plots proxy with histogram removed."""
            return _PlotsProxy(self._real.plots)  # type: ignore[union-attr]

    reports_proxy = Reports(data=_DataProxy(data))  # type: ignore[arg-type]
    html = reports_proxy.full()
    assert "<!DOCTYPE html>" in html


def test_full_report_with_integer_index_degrades_gracefully():
    """full() supports integer indexes by skipping calendar-based charts with a warning.

    Charts that aggregate by calendar period (snapshot, monthly_heatmap,
    yearly_returns) cannot be computed without a temporal index; the report
    renders the remaining charts and warns about the skipped ones.
    """
    from jquantstats import Data

    returns = pl.DataFrame({"A": [0.01, -0.02, 0.015, 0.0, 0.005] * 4})
    data = Data(returns=returns, index=pl.DataFrame({"index": list(range(20))}))
    with pytest.warns(UserWarning, match="skipping calendar-based charts: snapshot, monthly_heatmap"):
        html = data.reports.full()
    assert "<!DOCTYPE html>" in html
    assert "plotly" in html  # the CDN moved to the first *rendered* chart


def test_full_escapes_user_supplied_strings():
    """A column name or title carrying markup is escaped, never emitted as raw HTML."""
    from jquantstats import Data

    n = 60
    returns = pl.DataFrame(
        {
            "Date": [date(2024, 1, 1) + timedelta(days=i) for i in range(n)],
            "<script>x</script>": [0.01 * ((-1) ** i) + 0.001 for i in range(n)],
        }
    )
    html = Data.from_returns(returns=returns).reports.full(title="<b>Report</b>")

    assert "<script>x</script>" not in html
    assert "&lt;script&gt;x&lt;/script&gt;" in html
    assert "<b>Report</b>" not in html
    assert "&lt;b&gt;Report&lt;/b&gt;" in html


def test_avg_underwater_drawdown_row(data, reports):
    """The row is named after what it averages and is rendered as a percentage."""
    df = reports.metrics()
    value = df.filter(pl.col("Metric") == "Avg Underwater Drawdown")["AAPL"].item()
    assert value == pytest.approx(100 * data.stats.avg_drawdown()["AAPL"])
    html = _metrics_table_html(df)
    assert f'<td class="metric-name">Avg Underwater Drawdown</td><td class="metric-value">{value:.2f}%</td>' in html


@pytest.mark.parametrize("periods", [None, 100])
def test_alpha_uses_the_periods_per_year(periods: int | None) -> None:
    """The Alpha row is annualised with the number that is passed to the report (#1248)."""
    dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(60)]
    values = np.random.default_rng(1).normal(0.0, 0.01, (60, 2))
    data = Data.from_returns(
        returns=pl.DataFrame({"date": dates, "A": values[:, 0]}),
        benchmark=pl.DataFrame({"date": dates, "M": values[:, 1]}),
    )
    metrics = data.reports.metrics(mode="full", periods_per_year=periods)
    alpha = metrics.filter(pl.col("Metric") == "Alpha")["A"].item()
    assert alpha == pytest.approx(data.stats.greeks(periods_per_year=periods)["A"]["alpha"] * 100.0)
