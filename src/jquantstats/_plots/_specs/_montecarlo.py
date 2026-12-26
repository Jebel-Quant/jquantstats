"""Spec builders for the Monte Carlo charts.

Both show the simulation behind ``data.stats.montecarlo*``: `montecarlo_spec`
draws the simulated paths themselves, `montecarlo_distribution_spec` shows one
metric per path and where the observed value falls among them.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from ..._compounding import check_compoundable
from ..._periods import returns_per_year
from .._spec import Axis, FigureSpec, HistogramSeries, HoverSpec, LineSeries, Panel, RefLine
from .._style import hex_to_rgba, ticker_colors

if TYPE_CHECKING:
    from jquantstats._protocol import DataLike

__all__ = ["METRICS", "montecarlo_distribution_spec", "montecarlo_spec"]

#: Metrics a simulated path can be reduced to, and how each is labelled.
METRICS = {"sharpe": "Sharpe Ratio", "drawdown": "Max Drawdown", "cagr": "CAGR"}

# Simulated paths are drawn very faintly: the point is the shape of the bundle,
# not any individual path. The observed path is heavier so it stands clear.
_SIM_ALPHA = 0.12
_SIM_WIDTH = 1
_OBSERVED_WIDTH = 2.5

_OVERLAY_OPACITY = 0.6

# The plot methods default to this seed, so the same data always yields the same chart.
DEFAULT_SEED = 42


def _split_columns(frame: pl.DataFrame) -> tuple[str, list[str]]:
    """Separate the date column from the value columns.

    Args:
        frame: A frame whose first column is the date axis.

    Returns:
        tuple[str, list[str]]: The date column name and every other column.

    """
    date_col = frame.columns[0]
    return date_col, [c for c in frame.columns if c != date_col]


def _require_positive(n: int, period: int) -> None:
    """Reject non-positive simulation counts or path lengths.

    Args:
        n: Number of simulations.
        period: Observations per simulation.

    Raises:
        ValueError: If either is not positive.

    """
    if n <= 0:
        raise ValueError("n must be a positive integer")  # noqa: TRY003
    if period <= 0:
        raise ValueError("period must be a positive integer")  # noqa: TRY003


def _path(returns: np.ndarray, length: int) -> np.ndarray:
    """Compound returns to a path that starts at 1.0.

    Args:
        returns: Returns after the start.
        length: Maximum number of points, including the start.

    Returns:
        np.ndarray: The path.

    """
    return np.cumprod(np.concatenate(([1.0], 1.0 + returns)))[:length]


def montecarlo_spec(
    data: DataLike,
    n: int,
    period: int,
    title: str,
    figsize: tuple[int, int] | None,
    seed: int | np.random.Generator | None = DEFAULT_SEED,
) -> FigureSpec:
    """Describe the Monte Carlo fan chart.

    Args:
        data: The dataset to plot.
        n: Number of simulated paths per asset.
        period: Observations per path.
        title: Chart title.
        figsize: Optional ``(width, height)`` in pixels.
        seed: Seed or generator for the random draws.

    Returns:
        FigureSpec: *n* faint simulated paths per asset, with the observed
        path drawn over them.

    Raises:
        ValueError: If *n* or *period* is not positive.

    """
    _require_positive(n, period)

    df = data.all
    date_col, tickers = _split_columns(df)
    check_compoundable(df, tickers)
    colors = ticker_colors(tickers)

    sample_len = min(period, df.height)
    steps = sample_len - 1  # every path starts at 1.0
    paths = data.stats._simulate_distribution(n=n, period=steps, seed=seed) if steps else {}

    lines = []
    for ticker in tickers:
        # A stream that starts later or ends earlier is drawn on its own dates.
        observed = df.select(date_col, pl.col(ticker).cast(pl.Float64)).drop_nulls(ticker).tail(sample_len)
        dates = observed[date_col].to_list()

        for i in range(n):
            draws = paths[ticker][i] if steps else np.array([], dtype=np.float64)
            lines.append(
                LineSeries(
                    name=f"{ticker} Sim",
                    x=dates,
                    y=_path(draws, len(dates)),
                    color=hex_to_rgba(colors[ticker], alpha=_SIM_ALPHA),
                    width=_SIM_WIDTH,
                    # One legend entry for the whole bundle, not n of them.
                    legend_group=f"{ticker}_sim",
                    show_legend=(i == 0),
                    hover=HoverSpec(
                        label=f"{ticker} Sim",
                        value_format="float2",
                        suffix="x",
                        date_header=False,
                        hide_extra=True,
                    ),
                )
            )

        lines.append(
            LineSeries(
                name=f"{ticker} Observed",
                x=dates,
                y=_path(observed[ticker].to_numpy()[1:], len(dates)),
                color=colors[ticker],
                width=_OBSERVED_WIDTH,
                legend_group=f"{ticker}_obs",
                hover=HoverSpec(
                    label=f"{ticker} Observed",
                    value_format="float2",
                    suffix="x",
                    date_header=False,
                    hide_extra=True,
                ),
            )
        )

    panel = Panel(lines=tuple(lines), yaxis=Axis(title="Cumulative Return", tick_format="float2"))
    return FigureSpec(title=title, panels=(panel,), figsize=figsize)


def _metric_value(returns: np.ndarray, metric_key: str, periods_per_year: float) -> float:
    """Reduce the observed return path to a single number.

    Args:
        returns: The path's per-period returns.
        metric_key: One of ``"sharpe"``, ``"drawdown"`` or ``"cagr"``.
        periods_per_year: Annualisation factor.

    Returns:
        float: The metric's value for this path, NaN where it is undefined.

    """
    if returns.size == 0:
        return float("nan")
    if metric_key == "sharpe":
        std = returns.std(ddof=1) if returns.size > 1 else 0.0
        return float(math.sqrt(periods_per_year) * returns.mean() / std) if std > 0 else float("nan")
    path = np.cumprod(1.0 + returns)
    if metric_key == "drawdown":
        # The peak starts at the initial capital, so a first-day loss counts.
        hwm = np.maximum(np.maximum.accumulate(path), 1.0)
        return float(np.min(path / hwm - 1.0))
    return float(path[-1] ** (periods_per_year / returns.size) - 1.0) if path[-1] > 0 else float("nan")


def montecarlo_distribution_spec(
    data: DataLike,
    n: int,
    period: int,
    metric: str,
    title: str,
    figsize: tuple[int, int] | None,
    seed: int | np.random.Generator | None = DEFAULT_SEED,
) -> FigureSpec:
    """Describe the distribution of a metric across simulated paths.

    Args:
        data: The dataset to plot.
        n: Number of simulations per asset.
        period: Observations per simulation.
        metric: One of ``"sharpe"``, ``"drawdown"`` or ``"cagr"``.
        title: Chart title.
        figsize: Optional ``(width, height)`` in pixels.
        seed: Seed or generator for the random draws.

    Returns:
        FigureSpec: One histogram per asset, each with a marker at the
        observed value.

    Raises:
        ValueError: If *n* or *period* is not positive, or *metric* is not one
            of the supported names.

    """
    _require_positive(n, period)

    metric_key = metric.strip().lower()
    if metric_key not in METRICS:
        raise ValueError("metric must be one of: sharpe, drawdown, cagr")  # noqa: TRY003

    if metric_key == "sharpe":
        simulated = data.stats.montecarlo_sharpe(n=n, period=period, seed=seed)
    elif metric_key == "drawdown":
        simulated = data.stats.montecarlo_drawdown(n=n, period=period, seed=seed)
    else:
        simulated = data.stats.montecarlo_cagr(n=n, period=period, seed=seed)

    df = data.all
    _, tickers = _split_columns(df)
    colors = ticker_colors(tickers)

    histograms = []
    ref_lines = []
    for ticker in tickers:
        values = simulated[ticker]
        histograms.append(
            HistogramSeries(
                name=ticker,
                values=values.filter(values.is_finite()).to_list(),
                color=colors[ticker],
                opacity=_OVERLAY_OPACITY,
                hover=HoverSpec(
                    label=ticker,
                    value_format="float4",
                    date_header=False,
                    axis="x",
                    hide_extra=True,
                ),
            )
        )
        history = df[ticker].cast(pl.Float64).drop_nulls().drop_nans().tail(period).to_numpy()
        observed = _metric_value(history, metric_key, returns_per_year(data._periods_per_year, df[ticker]))
        if math.isfinite(observed):
            ref_lines.append(
                RefLine(
                    value=observed,
                    orientation="v",
                    color=colors[ticker],
                    width=2,
                    dash="dash",
                    label=f"{ticker} observed",
                )
            )

    panel = Panel(
        histograms=tuple(histograms),
        ref_lines=tuple(ref_lines),
        xaxis=Axis(title=METRICS[metric_key]),
        yaxis=Axis(title="Count"),
    )
    # No range selector: the x-axis is the metric's value, not time.
    return FigureSpec(
        title=title,
        panels=(panel,),
        figsize=figsize,
        date_range_selector=False,
        bar_mode="overlay",
    )
