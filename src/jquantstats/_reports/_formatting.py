"""Shared formatting helpers for report modules."""

from __future__ import annotations

import math
from datetime import datetime, time
from pathlib import Path
from typing import Any, TypeGuard

import plotly.io as pio
import polars as pl
from jinja2 import Environment, FileSystemLoader, select_autoescape

# templates/ lives one level above this subpackage (at src/jquantstats/templates/)
_TEMPLATES_DIR = Path(__file__).parent.parent / "templates"
_env = Environment(
    loader=FileSystemLoader(_TEMPLATES_DIR),
    autoescape=select_autoescape(["html"]),
)


def _is_finite(v: Any) -> TypeGuard[int | float]:
    """Return True when *v* is a real, finite number."""
    if not isinstance(v, (int, float)):
        return False
    return math.isfinite(float(v))


def _fmt(value: Any, fmt: str = ".4f", suffix: str = "") -> str:
    """Format *value* for display; return ``"N/A"`` for non-finite values."""
    if not _is_finite(value):
        return "N/A"
    return f"{float(value):{fmt}}{suffix}"


def _are_midnights(dates: pl.Series) -> bool:
    """Return True when *dates* are datetimes that are all at midnight, in their own time zone."""
    return isinstance(dates.dtype, pl.Datetime) and bool((dates.dt.time() == time(0)).all())


def _date_text(value: Any, midnights: bool) -> str:
    """Format a date for display, without the time if all dates are midnights.

    Args:
        value: A date, a datetime, or a row number for data without dates.
        midnights: Whether all dates of the data are midnights, as told by
            `_are_midnights`.

    Returns:
        The text, such as ``"2024-01-31"``.
    """
    return str(value.date() if midnights and isinstance(value, datetime) else value)


def _plotly_div(fig: Any, include_plotlyjs: bool | str = False) -> str:
    """Serialise a Plotly figure to a standalone HTML ``<div>``."""
    return str(pio.to_html(fig, full_html=False, include_plotlyjs=include_plotlyjs))


def _table_html(header_cells: str, body_html: str) -> str:
    """Wrap pre-rendered table cells and body rows in the shared report table shell."""
    return (
        '<table class="stats-table">'
        "<thead><tr>"
        f'<th class="metric-header">Metric</th>{header_cells}'
        "</tr></thead>"
        f"<tbody>{body_html}</tbody>"
        "</table>"
    )
