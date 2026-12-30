"""HTML fragments for the self-contained performance report.

These helpers turn the metrics table, drawdown summary, and Plotly
charts assembled by ``Reports.full`` into HTML fragments, which
``templates/data_report.html`` assembles into a single dark-themed
document.
"""

from __future__ import annotations

import logging
from html import escape
from typing import Any

import polars as pl

from ._formatting import are_midnights, date_text, format_value, plotly_div, table_html

_logger = logging.getLogger(__name__)

# ── Metrics-table section layout ───────────────────────────────────────────────

_SECTION_SPANS: list[tuple[str, list[str]]] = [
    (
        "Overview",
        [
            "Start Period",
            "End Period",
            "Time in Market",
            "Cumulative Return",
            "CAGR",
        ],
    ),
    (
        "Risk-Adjusted Ratios",
        [
            "Sharpe",
            "Prob. Sharpe Ratio",
            "Sortino",
            "Sortino / √2",
            "Omega",
        ],
    ),
    (
        "Drawdown",
        [
            "Max Drawdown",
            "Max DD Duration",
            "Avg Underwater Drawdown",
            "Recovery Factor",
            "Ulcer Index",
            "Serenity Index",
        ],
    ),
    (
        "Trading",
        [
            "Gain/Pain Ratio",
            "Gain/Pain (1M)",
            "Payoff Ratio",
            "Profit Factor",
            "Common Sense Ratio",
            "CPC Index",
            "Tail Ratio",
            "Outlier Win Ratio",
            "Outlier Loss Ratio",
        ],
    ),
    (
        "Recent Returns",
        [
            "MTD",
            "3M",
            "6M",
            "YTD",
            "1Y",
            "3Y (ann.)",
            "5Y (ann.)",
            "All-time (ann.)",
        ],
    ),
    (
        "Smart Ratios",
        ["Smart Sharpe", "Smart Sortino", "Smart Sortino / √2"],
    ),
    (
        "Risk",
        [
            "Volatility (ann.)",
            "Calmar",
            "Risk-Adjusted Return",
            "Risk-Return Ratio",
            "Ulcer Performance Index",
            "Skew",
            "Kurtosis",
        ],
    ),
    (
        "Averages",
        [
            "Avg. Return",
            "Avg. Win",
            "Avg. Loss",
            "Win/Loss Ratio",
            "Profit Ratio",
            "Win Rate",
            "Monthly Win Rate",
        ],
    ),
    (
        "Expected Returns",
        ["Expected Daily", "Expected Monthly", "Expected Yearly"],
    ),
    (
        "Tail Risk",
        [
            "Kelly Criterion",
            "Risk of Ruin",
            "Daily VaR",
            "Expected Shortfall (cVaR)",
        ],
    ),
    (
        "Streaks",
        ["Max Consecutive Wins", "Max Consecutive Losses"],
    ),
    (
        "Best / Worst",
        ["Best Day", "Worst Day"],
    ),
    (
        "Benchmark",
        ["Beta", "Alpha", "Correlation", "R²", "Treynor Ratio"],
    ),
]

_PCT_METRICS: frozenset[str] = frozenset(
    {
        "Time in Market",
        "Cumulative Return",
        "CAGR",
        "Prob. Sharpe Ratio",
        "Max Drawdown",
        "Avg Underwater Drawdown",
        "MTD",
        "3M",
        "6M",
        "YTD",
        "1Y",
        "3Y (ann.)",
        "5Y (ann.)",
        "All-time (ann.)",
        "Volatility (ann.)",
        "Risk-Adjusted Return",
        "Avg. Return",
        "Avg. Win",
        "Avg. Loss",
        "Win Rate",
        "Monthly Win Rate",
        "Expected Daily",
        "Expected Monthly",
        "Expected Yearly",
        "Kelly Criterion",
        "Risk of Ruin",
        "Daily VaR",
        "Expected Shortfall (cVaR)",
        "Best Day",
        "Worst Day",
        "Alpha",
        "Correlation",
    }
)


def metrics_table_html(df: pl.DataFrame) -> str:
    """Render a metrics DataFrame as a styled HTML table with section headers.

    Args:
        df: DataFrame with a ``"Metric"`` column and one column per asset.

    Returns:
        An HTML ``<table>`` string.

    """
    assets = [c for c in df.columns if c != "Metric"]
    rows_by_label: dict[str, dict[str, Any]] = {
        str(row["Metric"]): {a: row.get(a) for a in assets} for row in df.iter_rows(named=True)
    }

    n_cols = len(assets) + 1
    header_cells = "".join(f'<th class="asset-header">{escape(a)}</th>' for a in assets)
    parts: list[str] = []

    rendered: set[str] = set()
    for section_label, section_metrics in _SECTION_SPANS:
        section_rows = _section_rows_html(section_metrics, rows_by_label, assets, rendered)
        if section_rows:
            parts.append(
                f'<tr class="table-section-header"><td colspan="{n_cols}"><strong>{section_label}</strong></td></tr>\n'
            )
            parts.extend(section_rows)

    # Anything not matched by a section (e.g. string-valued rows like dates)
    parts.extend(_unmatched_rows_html(rows_by_label, rendered, assets))

    return table_html(header_cells, "".join(parts))


def _section_rows_html(
    section_metrics: Any,
    rows_by_label: dict[str, dict[str, Any]],
    assets: list[str],
    rendered: set[str],
) -> list[str]:
    """Render the ``<tr>`` rows for one metric section, in section order.

    Args:
        section_metrics: Ordered metric labels belonging to the section.
        rows_by_label: Lookup of metric label → per-asset values.
        assets: Asset column names, in output order.
        rendered: Mutable set of labels already emitted; updated in place so
            the caller can render unmatched rows afterwards.

    Returns:
        A list of HTML ``<tr>`` strings (empty when no metric matched).

    """
    section_rows: list[str] = []
    for label in section_metrics:
        if label not in rows_by_label:
            continue
        vals = rows_by_label[label]
        rendered.add(label)
        suffix = "%" if label in _PCT_METRICS else ""
        cells = "".join(f'<td class="metric-value">{format_value(vals.get(a), ".2f", suffix)}</td>' for a in assets)
        section_rows.append(f'<tr><td class="metric-name">{label}</td>{cells}</tr>\n')
    return section_rows


def _unmatched_rows_html(
    rows_by_label: dict[str, dict[str, Any]],
    rendered: set[str],
    assets: list[str],
) -> list[str]:
    """Render rows not claimed by any section (e.g. string-valued date rows).

    Args:
        rows_by_label: Lookup of metric label → per-asset values.
        rendered: Labels already emitted by the section pass.
        assets: Asset column names, in output order.

    Returns:
        A list of HTML ``<tr>`` strings for the leftover labels.

    """
    parts: list[str] = []
    for label, vals in rows_by_label.items():
        if label in rendered:
            continue
        raw = next(iter(vals.values()), None)
        if isinstance(raw, str):
            cells = "".join(f'<td class="metric-value">{vals.get(a, "")}</td>' for a in assets)
        else:
            cells = "".join(f'<td class="metric-value">{format_value(vals.get(a), ".4f")}</td>' for a in assets)
        parts.append(f'<tr><td class="metric-name">{label}</td>{cells}</tr>\n')
    return parts


def drawdowns_section_html(data: Any, assets: list[str]) -> str:
    """Render worst-5 drawdown periods per asset as HTML tables.

    Args:
        data: The DataLike object (accessed via ``getattr`` for stats).
        assets: List of asset column names to render.

    Returns:
        HTML string containing one table per asset, or a notice if the details
        cannot be computed; the error is then logged with its traceback.

    """
    stats = getattr(data, "stats", None)
    if stats is None:
        return "<p>No drawdown data available.</p>"

    parts: list[str] = []
    try:
        dd_dict: dict[str, pl.DataFrame] = stats.drawdown_details()
    except Exception:
        _logger.exception("Drawdown details failed; the report shows a notice instead")
        return "<p>Drawdown details unavailable.</p>"

    all_df: pl.DataFrame | None = getattr(data, "all", None)
    midnights = all_df is not None and are_midnights(all_df.to_series(0))

    for asset in assets:
        df = dd_dict.get(asset)
        if df is None or len(df) == 0:
            parts.append(f"<h3>{escape(asset)}</h3><p>No drawdown periods found.</p>")
            continue

        worst5 = df.sort("max_drawdown").head(5)
        rows = "".join(
            f"<tr>"
            f"<td>{date_text(row.get('start', ''), midnights)}</td>"
            f"<td>{date_text(row.get('valley', ''), midnights)}</td>"
            f"<td>{date_text(row.get('end') or '—', midnights)}</td>"
            f"<td>{format_value(row.get('max_drawdown'), '.2%')}</td>"
            f"<td>{row.get('duration', '') or '—'}</td>"
            f"</tr>"
            for row in worst5.iter_rows(named=True)
        )
        parts.append(
            f"<h3>{escape(asset)}</h3>"
            '<table class="stats-table">'
            "<thead><tr>"
            "<th>Start</th><th>Valley</th><th>End</th><th>Max DD</th><th>Duration</th>"
            "</tr></thead>"
            f"<tbody>{rows}</tbody></table>"
        )

    return "\n".join(parts)


def try_plotly_div(fig: Any, include_cdn: bool = False) -> str:
    """Convert a Plotly figure to an HTML div string.

    Args:
        fig: A Plotly Figure object (or anything with ``to_html``).
        include_cdn: Include the Plotly JS CDN ``<script>`` tag. Defaults to False.

    Returns:
        An HTML string, or an empty string if conversion fails; the error is
        then logged with its traceback.

    """
    try:
        return plotly_div(fig, include_plotlyjs="cdn" if include_cdn else False)
    except Exception:
        _logger.exception("Could not convert %s to a chart; the report omits it", type(fig).__name__)
        return ""


# ── Reports dataclass ─────────────────────────────────────────────────────────
