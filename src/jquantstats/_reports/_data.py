"""Financial report generation from returns data."""

from __future__ import annotations

import dataclasses
import warnings
from datetime import date
from typing import TYPE_CHECKING, Any, cast

import polars as pl

if TYPE_CHECKING:
    from jquantstats._protocol import DataLike

from .._compounding import check_compoundable
from .._periods import resolve_periods, returns_per_year
from .._plots._backend import plot_backend
from ._formatting import _are_midnights, _date_text, _env
from ._html import (
    _drawdowns_section_html,
    _metrics_table_html,
    _try_plotly_div,
)
from ._metrics import (
    _add_drawdown_rows,
    _add_full_mode_rows,
    _add_overview_rows,
    _add_recent_returns_rows,
    _add_risk_adjusted_rows,
    _add_trading_rows,
    _build_metrics_df,
)


def _excess_stats(data: DataLike, rf: float, annual: dict[str, float]) -> Any:
    """Return the stats facade of *data* with the risk-free rate taken off its returns.

    Args:
        data: The dataset to adjust.
        rf: Annualised risk-free rate.
        annual: Returns per year of each column, used to convert *rf* to a
            per-period rate, ``(1 + rf) ** (1 / annual) - 1``.

    Returns:
        The stats of the excess returns (assets and benchmark), or the
        unchanged ``data.stats`` when *rf* is zero.

    """
    if rf == 0.0:
        return data.stats

    def _less_rf(frame: pl.DataFrame) -> pl.DataFrame:
        """Subtract the per-period rate from every column."""
        return frame.with_columns(pl.col(c) - ((1.0 + rf) ** (1.0 / annual[c]) - 1.0) for c in frame.columns)

    benchmark = data.benchmark
    excess = dataclasses.replace(
        cast(Any, data),
        returns=_less_rf(data.returns),
        benchmark=None if benchmark is None else _less_rf(benchmark),
    )
    return excess.stats


class Reports:
    """A class for generating financial reports from Data objects.

    This class provides methods for calculating and formatting various financial metrics
    into report-ready formats such as DataFrames.
    """

    __slots__ = ("_data",)

    def __init__(self, data: DataLike) -> None:
        self._data = data

    def metrics(
        self,
        mode: str = "basic",
        periods_per_year: int | float | None = None,
        rf: float = 0.0,
    ) -> pl.DataFrame:
        """Comprehensive performance metrics table matching ``qs.reports.metrics``.

        Computes an ordered set of performance, risk, and trading metrics for
        every asset in the dataset and returns them as a tidy DataFrame.

        Args:
            mode: ``"basic"`` (default) for core metrics, ``"full"`` for the
                extended set including smart ratios, expected returns, streaks,
                best/worst periods, win rates, and benchmark greeks.
            periods_per_year: Annualisation factor. Defaults to the value
                inferred from the dates, as in ``data.stats``. QuantStats always
                assumes 252.
            rf: Annualised risk-free rate used in ratio calculations.
                Defaults to 0.0. It applies to the Sharpe, Sortino, Omega
                and Treynor rows (including the probabilistic and smart
                variants), which use the returns in excess of the per-period
                rate, and to the Serenity Index and Ulcer Performance Index,
                which subtract it from the total return. Returns, volatility,
                drawdowns and Gain/Pain are not adjusted.

        Returns:
            pl.DataFrame: One row per metric, one column per asset, plus a
            leading ``"Metric"`` column with the metric label.

        Raises:
            ReturnBelowMinusOneError: If any return is below -100%.
            ValueError: If *periods_per_year* is not positive and finite.

        """
        s = self._data.stats
        ppy = periods_per_year
        rows_per_year = self._data._periods_per_year
        annual = {
            col: float(resolve_periods(ppy, returns_per_year(rows_per_year, series), "periods_per_year"))
            for col, series in self._data.items()
        }
        excess = _excess_stats(self._data, rf, annual)
        is_full = mode.lower() == "full"

        rows: list[tuple[str, dict[str, Any]]] = []

        all_df: pl.DataFrame | None = getattr(self._data, "all", None)
        asset_cols: list[str] = []
        date_col: str | None = None
        has_dates = False

        if all_df is not None:  # pragma: no branch — Data always exposes .all; getattr default is defensive
            date_col = all_df.columns[0]
            asset_cols = [c for c in all_df.columns if c != date_col]
            has_dates = all_df[date_col].dtype.is_temporal()
            check_compoundable(all_df, asset_cols)

        _add_overview_rows(rows, s, ppy)
        _add_risk_adjusted_rows(rows, excess, ppy)
        _add_drawdown_rows(rows, s, rf)
        _add_trading_rows(rows, s)

        if has_dates and date_col is not None and all_df is not None:  # pragma: no branch
            _add_recent_returns_rows(rows, all_df, date_col, asset_cols, annual, ppy, s)

        if is_full:
            _add_full_mode_rows(rows, s, excess, rf, ppy, self._data, all_df, date_col, asset_cols)

        return _build_metrics_df(rows)

    def full(
        self,
        title: str = "Performance Report",
        periods_per_year: int | float | None = None,
        rf: float = 0.0,
    ) -> str:
        """Generate a self-contained HTML performance report.

        Combines a comprehensive metrics table (full mode), worst-5 drawdown
        periods per asset, and interactive Plotly charts into a single
        dark-themed HTML document.

        Args:
            title: Page ``<h1>`` title. Defaults to ``"Performance Report"``.
            periods_per_year: Annualisation factor passed to
                `metrics`. Defaults to the value inferred from the dates.
                It also applies to the rolling charts.
            rf: Annualised risk-free rate passed to `metrics`. Defaults to
                0.0.

        Returns:
            str: A complete, self-contained HTML document.

        """
        # ── Metrics ───────────────────────────────────────────────────────────
        metrics_df = self.metrics(mode="full", periods_per_year=periods_per_year, rf=rf)
        assets = [c for c in metrics_df.columns if c != "Metric"]
        metrics_html = _metrics_table_html(metrics_df)

        # ── Period info for header ────────────────────────────────────────────
        all_df: pl.DataFrame | None = getattr(self._data, "all", None)
        period_info, temporal_index = _report_period_info(all_df)

        # ── Drawdowns ─────────────────────────────────────────────────────────
        drawdowns_html = _drawdowns_section_html(self._data, assets)

        # ── Charts ────────────────────────────────────────────────────────────
        plots = getattr(self._data, "plots", None)
        charts_html = _report_charts_html(plots, temporal_index, periods_per_year)

        return _env.get_template("data_report.html").render(
            title=title,
            period_info=period_info,
            assets_str=", ".join(assets),
            metrics_html=metrics_html,
            drawdowns_html=drawdowns_html,
            charts_html=charts_html,
            footer_date=str(date.today()),
        )


def _report_period_info(all_df: pl.DataFrame | None) -> tuple[str, bool]:
    """Derive the header period string and whether the index is temporal.

    Args:
        all_df: The combined ``Data.all`` frame, or ``None`` if unavailable.

    Returns:
        A ``(period_info, temporal_index)`` tuple. ``period_info`` is empty
        for a non-temporal (integer) index.

    """
    period_info = ""
    temporal_index = False
    if all_df is not None:  # pragma: no branch — Data always exposes .all; getattr default is defensive
        date_col = all_df.columns[0]
        temporal_index = all_df[date_col].dtype.is_temporal()
        if temporal_index:
            dates = all_df[date_col]
            midnights = _are_midnights(dates)
            start, end = _date_text(dates.min(), midnights), _date_text(dates.max(), midnights)
            n = len(all_df)
            period_info = f"{start} → {end} | {n:,} observations"
    return period_info, temporal_index


def _report_charts_html(plots: Any, temporal_index: bool, periods_per_year: int | float | None = None) -> str:
    """Render every available report chart as embedded Plotly ``<div>`` HTML.

    Calendar-based charts (which resample by ``dt.year``/``dt.month``) are
    skipped with a warning when the index is not temporal.

    Args:
        plots: The ``Data.plots`` facade, or ``None`` if unavailable.
        temporal_index: Whether the underlying index is date/datetime typed.
        periods_per_year: Annualisation factor of the rolling charts, or
            ``None`` to infer it from the dates.

    Returns:
        Concatenated chart HTML, or a placeholder when none could be rendered.

    """
    chart_parts: list[str] = []
    if plots is not None:  # pragma: no branch — Data always exposes .plots; getattr default is defensive
        _chart_methods: list[tuple[str, dict[str, Any]]] = [
            ("snapshot", {}),
            ("returns", {}),
            ("drawdown", {}),
            ("rolling_sharpe", {"periods_per_year": periods_per_year}),
            ("rolling_volatility", {"periods_per_year": periods_per_year}),
            ("monthly_heatmap", {}),
            ("yearly_returns", {}),
            ("histogram", {}),
        ]
        # These charts aggregate by calendar period (resample, dt.year/
        # dt.month) and cannot be computed for an integer index.
        _calendar_charts = {"snapshot", "monthly_heatmap", "yearly_returns"}
        if not temporal_index:
            skipped = ", ".join(m for m, _ in _chart_methods if m in _calendar_charts)
            warnings.warn(
                f"Index is not temporal; skipping calendar-based charts: {skipped}.",
                stacklevel=2,
            )
        # The report embeds Plotly JSON and links plotly.js, so its charts must be
        # Plotly figures no matter what `set_plot_backend` has been told. Without
        # this, a matplotlib default would leave every chart silently blank:
        # `_try_plotly_div` only logs the resulting failure and returns "".
        with plot_backend("plotly"):
            chart_parts = _collect_chart_divs(plots, _chart_methods, _calendar_charts, temporal_index)

    return "\n".join(chart_parts) if chart_parts else "<p>No charts available.</p>"


def _collect_chart_divs(
    plots: Any,
    chart_methods: list[tuple[str, dict[str, Any]]],
    calendar_charts: set[str],
    temporal_index: bool,
) -> list[str]:
    """Render each requested chart to an embedded ``<div>``, skipping the impossible.

    Args:
        plots: The ``Data.plots`` facade.
        chart_methods: Ordered ``(method_name, kwargs)`` pairs to attempt.
        calendar_charts: Method names that require a temporal index.
        temporal_index: Whether the underlying index is date/datetime typed.

    Returns:
        The successfully rendered chart ``<div>`` strings, in request order.

    """
    chart_parts: list[str] = []
    for method, kwargs in chart_methods:
        if not temporal_index and method in calendar_charts:
            continue
        fn = getattr(plots, method, None)
        if fn is None:
            continue
        div = _try_plotly_div(fn(**kwargs), include_cdn=not chart_parts)
        if div:  # pragma: no branch — _try_plotly_div only returns falsy on render failure
            chart_parts.append(f'<div style="margin-bottom:24px">{div}</div>')
    return chart_parts
