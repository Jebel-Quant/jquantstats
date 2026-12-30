"""HTML report generation for portfolio analytics.

This module defines the Report facade which produces a self-contained HTML
document containing all relevant performance numbers and interactive Plotly
visualisations for a Portfolio.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from html import escape
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl

if TYPE_CHECKING:
    import plotly.graph_objects as go

    from ._protocol import PortfolioLike

from .._plots._backend import plot_backend
from ..exceptions import JQuantStatsError, MissingDateColumnError
from ._formatting import are_midnights, date_text, env, format_value, is_finite, plotly_div, table_html

_logger = logging.getLogger(__name__)


def _unavailable_html(what: str, exc: Exception) -> str:
    """Return the notice shown in place of a report section that failed.

    A `JQuantStatsError` describes the caller's data and is explained by the
    notice itself. Anything else is unexpected, so it is also logged.

    Args:
        what: Name of the missing section, e.g. ``"Chart"``.
        exc: The exception that prevented the section from being built.

    Returns:
        An HTML paragraph with the escaped exception text.
    """
    if not isinstance(exc, JQuantStatsError):
        _logger.error("%s failed; the report shows a notice instead", what, exc_info=exc)
    return f'<p class="chart-unavailable">{what} unavailable: {escape(str(exc))}</p>'


# ── Stats table ───────────────────────────────────────────────────────────────

_METRIC_FORMATS: dict[str, tuple[str, str]] = {
    "avg_return": (".2%", ""),
    "avg_win": (".2%", ""),
    "avg_loss": (".2%", ""),
    "best": (".2%", ""),
    "worst": (".2%", ""),
    "sharpe": (".2f", ""),
    "calmar": (".2f", ""),
    "recovery_factor": (".2f", ""),
    "max_drawdown": (".2%", ""),
    "avg_drawdown": (".2%", ""),
    "max_drawdown_duration": (".0f", " days"),
    "win_rate": (".1%", ""),
    "monthly_win_rate": (".1%", ""),
    "profit_factor": (".2f", ""),
    "payoff_ratio": (".2f", ""),
    "volatility": (".2%", ""),
    "skew": (".2f", ""),
    "kurtosis": (".2f", ""),
    "value_at_risk": (".2%", ""),
    "conditional_value_at_risk": (".2%", ""),
}

_METRIC_LABELS: dict[str, str] = {
    "avg_return": "Avg Return",
    "avg_win": "Avg Win",
    "avg_loss": "Avg Loss",
    "best": "Best Period",
    "worst": "Worst Period",
    "sharpe": "Sharpe Ratio",
    "calmar": "Calmar Ratio",
    "recovery_factor": "Recovery Factor",
    "max_drawdown": "Max Drawdown",
    "avg_drawdown": "Avg Underwater Drawdown",
    "max_drawdown_duration": "Max DD Duration",
    "win_rate": "Win Rate",
    "monthly_win_rate": "Monthly Win Rate",
    "profit_factor": "Profit Factor",
    "payoff_ratio": "Payoff Ratio",
    "volatility": "Volatility (ann.)",
    "skew": "Skewness",
    "kurtosis": "Kurtosis",
    "value_at_risk": "VaR (95 %)",
    "conditional_value_at_risk": "CVaR (95 %)",
}

# Metrics where the *highest* value across assets is highlighted.
_HIGHER_IS_BETTER: frozenset[str] = frozenset(
    {"sharpe", "calmar", "recovery_factor", "win_rate", "monthly_win_rate", "profit_factor", "payoff_ratio"}
)

_CATEGORIES: list[tuple[str, list[str]]] = [
    ("Returns", ["avg_return", "avg_win", "avg_loss", "best", "worst"]),
    ("Risk-Adjusted Performance", ["sharpe", "calmar", "recovery_factor"]),
    ("Drawdown", ["max_drawdown", "avg_drawdown", "max_drawdown_duration"]),
    ("Win / Loss", ["win_rate", "monthly_win_rate", "profit_factor", "payoff_ratio"]),
    ("Distribution & Risk", ["volatility", "skew", "kurtosis", "value_at_risk", "conditional_value_at_risk"]),
]


def stats_table_html(summary: pl.DataFrame) -> str:
    """Render a stats summary DataFrame as a styled HTML table.

    Args:
        summary: Output of `Stats.summary` — one row per metric,
            one column per asset plus a ``metric`` column.

    Returns:
        An HTML ``<table>`` string ready to embed in a page.
    """
    assets = [c for c in summary.columns if c != "metric"]

    # Build a fast lookup: metric_name → {asset: value}
    metric_data: dict[str, dict[str, Any]] = {}
    for row in summary.iter_rows(named=True):
        name = str(row["metric"])
        metric_data[name] = {a: row.get(a) for a in assets}

    header_cells = "".join(f'<th class="asset-header">{a}</th>' for a in assets)
    rows_html_parts: list[str] = []

    for category_label, metrics in _CATEGORIES:
        rows_html_parts.append(
            f'<tr class="table-section-header">'
            f'<td colspan="{len(assets) + 1}"><strong>{category_label}</strong></td>'
            f"</tr>\n"
        )
        for metric in metrics:
            if metric not in metric_data:
                continue
            rows_html_parts.append(_stats_metric_row_html(metric, metric_data[metric], assets))

    rows_html = "".join(rows_html_parts)
    return table_html(header_cells, rows_html)


def _best_asset(metric: str, values: dict[str, Any]) -> str | None:
    """Return the asset with the highest finite value, for higher-is-better metrics.

    Args:
        metric: The metric name being rendered.
        values: Mapping of asset name → value for this metric.

    Returns:
        The best asset name to highlight, or ``None`` when the metric is not
        higher-is-better or has no finite values.

    """
    if metric not in _HIGHER_IS_BETTER:
        return None
    finite_pairs = [(a, float(v)) for a, v in values.items() if is_finite(v)]
    if not finite_pairs:
        return None
    return max(finite_pairs, key=lambda x: x[1])[0]


def _stats_metric_row_html(metric: str, values: dict[str, Any], assets: list[str]) -> str:
    """Render a single metric row, highlighting the best asset where applicable.

    Args:
        metric: The metric name (drives label, format, and highlight rule).
        values: Mapping of asset name → value for this metric.
        assets: Asset column names, in output order.

    Returns:
        An HTML ``<tr>`` string for the metric.

    """
    fmt, suffix = _METRIC_FORMATS.get(metric, (".4f", ""))
    label = _METRIC_LABELS.get(metric, metric.replace("_", " ").title())
    best_asset = _best_asset(metric, values)
    cells = "".join(
        f'<td class="metric-value{"  best-value" if a == best_asset else ""}">'
        f"{format_value(values.get(a), fmt, suffix)}</td>"
        for a in assets
    )
    return f'<tr><td class="metric-name">{label}</td>{cells}</tr>\n'


# ── Chart serialisation ───────────────────────────────────────────────────────


def _figure_div(fig: go.Figure, include_plotlyjs: bool | str) -> str:
    """Return an HTML div string for *fig*.

    Args:
        fig: Plotly figure to serialise.
        include_plotlyjs: Passed directly to `plotly.io.to_html`.
            Pass ``"cdn"`` for the first figure so the CDN script tag is
            injected; pass ``False`` for all subsequent figures.

    Returns:
        HTML string (not a full page).
    """
    return plotly_div(fig, include_plotlyjs=include_plotlyjs)


# ── Report sections ───────────────────────────────────────────────────────────


def _period_info(prices: pl.DataFrame) -> tuple[str, str]:
    """Describe the period covered by the report.

    Args:
        prices: The portfolio's prices, with or without a ``date`` column.

    Returns:
        The period line of the page header, and the end date for the footer,
        which is empty when there are no dates.
    """
    periods = f"{prices.height:,} periods"
    if "date" not in prices.columns:
        return periods, ""
    dates = prices["date"]
    midnights = are_midnights(dates)
    start_date, end_date = date_text(dates.min(), midnights), date_text(dates.max(), midnights)
    return f"{start_date} → {end_date} &nbsp;|&nbsp; {periods}", end_date


def _chart_divs(pf: PortfolioLike) -> dict[str, str]:
    """Render every chart of the report.

    A chart that cannot be drawn is replaced by a notice, so one failure does
    not cost the reader the rest of the report.

    Args:
        pf: The portfolio to draw.

    Returns:
        Mapping of template variable to chart div or notice.
    """
    has_date = "date" in pf.prices.columns
    plots = pf.plots
    # Template variable, chart, and whether the chart needs a date column.
    charts: list[tuple[str, Callable[[], go.Figure], bool]] = [
        ("snapshot_div", plots.snapshot, False),
        ("rolling_sharpe_div", plots.rolling_sharpe_plot, False),
        ("rolling_vol_div", plots.rolling_volatility_plot, False),
        ("annual_sharpe_div", plots.annual_sharpe_plot, True),
        ("monthly_heatmap_div", plots.monthly_returns_heatmap, True),
        ("corr_div", plots.correlation_heatmap, False),
        ("lead_lag_div", plots.lead_lag_ir_plot, False),
        ("trading_cost_div", plots.trading_cost_impact_plot, False),
    ]

    divs: dict[str, str] = {}
    # The first chart includes Plotly.js from the CDN; the others reuse it.
    include_plotlyjs: bool | str = "cdn"
    # The report embeds Plotly JSON and links plotly.js, so its charts must be
    # Plotly figures no matter what `set_plot_backend` has been told. Without
    # this, a matplotlib default would leave every chart as a "Chart
    # unavailable" notice, because the resulting failure is caught below.
    with plot_backend("plotly"):
        for name, build_fig, needs_date in charts:
            if needs_date and not has_date:
                divs[name] = _unavailable_html("Chart", MissingDateColumnError("prices"))
                continue
            try:
                divs[name] = _figure_div(build_fig(), include_plotlyjs)
                include_plotlyjs = False
            except Exception as exc:
                divs[name] = _unavailable_html("Chart", exc)
    return divs


def _turnover_table_html(pf: PortfolioLike) -> str:
    """Render the turnover summary as an HTML table, or a notice if it fails.

    Args:
        pf: The portfolio to summarise.

    Returns:
        An HTML ``<table>`` string, or the notice shown in its place.
    """
    try:
        rows = "".join(
            f'<tr><td class="metric-name">{row["metric"].replace("_", " ").title()}</td>'
            f'<td class="metric-value">{row["value"]:.4f}</td></tr>'
            for row in pf.turnover_summary().iter_rows(named=True)
        )
    except Exception as exc:
        return _unavailable_html("Turnover data", exc)
    return (
        '<table class="stats-table">'
        "<thead><tr>"
        '<th class="metric-header">Metric</th>'
        '<th class="asset-header">Value</th>'
        "</tr></thead>"
        f"<tbody>{rows}</tbody>"
        "</table>"
    )


# ── Report facade ─────────────────────────────────────────────────────────────


class Report:
    """Facade for generating HTML reports from a Portfolio.

    Provides a `to_html` method that assembles a self-contained,
    dark-themed HTML document with a performance-statistics table and
    multiple interactive Plotly charts.

    Usage::

        report = portfolio.report
        html_str = report.to_html()
        report.to_html(path="output/report.html")
    """

    __slots__ = ("_portfolio",)

    def __init__(self, portfolio: PortfolioLike) -> None:
        self._portfolio = portfolio

    def to_html(
        self,
        title: str = "JQuantStats Portfolio Report",
        path: str | Path | None = None,
    ) -> str | Path:
        """Render a full HTML report as a string or save it to a file.

        The document is self-contained: Plotly.js is loaded once from the
        CDN and all charts are embedded as ``<div>`` elements.  No external
        CSS framework is required.

        Args:
            title: HTML ``<title>`` text and visible page heading.
            path: When given, write the report to this path and return the
                resolved `pathlib.Path`.  A ``.html`` suffix is appended
                automatically when *path* has no file extension.  When
                ``None`` (default) the HTML string is returned directly.

        Returns:
            The HTML string when *path* is ``None``, otherwise the resolved
            `pathlib.Path` of the written file.
        """
        pf = self._portfolio

        period_info, end_date = _period_info(pf.prices)
        html = env.get_template("portfolio_report.html").render(
            title=title,
            period_info=period_info,
            assets_list=", ".join(pf.assets),
            aum=f"{pf.aum:,.0f}",
            footer_date=end_date,
            stats_table=stats_table_html(pf.stats.summary()),
            turnover_html=_turnover_table_html(pf),
            container_max_width="1400px",
            **_chart_divs(pf),
        )

        if path is None:
            return html

        p = Path(path)
        if not p.suffix:
            p = p.with_suffix(".html")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(html, encoding="utf-8")
        return p
