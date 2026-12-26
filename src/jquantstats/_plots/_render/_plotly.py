"""Render a `FigureSpec` with Plotly.

This module owns every Plotly-specific decision: how a semantic
`~jquantstats._plots._spec.TickFormat` becomes a d3 format string, how a
`~jquantstats._plots._spec.HoverSpec` becomes a hovertemplate, and how the
shared layout is applied.

It deliberately reuses `_apply_base_layout` and `_apply_figsize` rather than
restating what they do. Those helpers already produce the layout every chart in
the package has, so routing through them is what lets a chart move onto the
spec/renderer split without altering a single byte of its rendered output — the
property the full-fidelity snapshot tests exist to pin.
"""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
import plotly.io as pio
import polars as pl
from plotly.subplots import make_subplots

from .._spec import (
    Axis,
    Band,
    BarSeries,
    BoxSeries,
    ColorScale,
    FigureSpec,
    HeatmapGrid,
    HistogramSeries,
    HoverSpec,
    LineSeries,
    Panel,
    RefLine,
    TickFormat,
    Values,
)

__all__ = ["render_plotly"]

# Marimo renders a figure through its mimetype rather than by writing HTML, and
# will not display one otherwise. Set here rather than at package import so that
# `import jquantstats` has no side effect on Plotly's global configuration; the
# first Plotly render is the earliest point it can possibly matter.
pio.renderers.default = "plotly_mimetype"


# Semantic tick format -> d3 format string, the vocabulary Plotly speaks.
_D3_FORMATS: dict[TickFormat, str] = {
    "float2": ".2f",
    "float4": ".4f",
    "percent0": ".0%",
    "percent1": ".1%",
    "percent2": ".2%",
    "currency0": ",.0f",
    "si2": ".2s",
}

# Semantic dash style -> Plotly's `line.dash` vocabulary.
_DASHES = {"solid": "solid", "dash": "dash"}

# Named colour ramp -> Plotly's colorscale stops.
# Named colour ramp -> what Plotly expects: explicit stops for the custom one,
# a built-in scale name for the rest.
_COLORSCALES: dict[ColorScale, list[list[float | str]] | str] = {
    "red_white_green": [[0, "#d62728"], [0.5, "#ffffff"], [1, "#2ca02c"]],
    "rdylgn": "RdYlGn",
    "rdbu_r": "RdBu_r",
}

# Bars are drawn without an outline throughout.
_BAR_OUTLINE = {"width": 0}


def _is_row_numbers(x: Values | None) -> bool:
    """Return whether the x-values of a series are numbers instead of dates.

    Args:
        x: The positions, or None if Plotly numbers the points.

    Returns:
        bool: True for numbers and for None.

    """
    return x is None or pl.Series(x).dtype.is_numeric()


def _is_over_row_numbers(spec: FigureSpec) -> bool:
    """Return whether all lines and bars of a chart are placed by numbers.

    Args:
        spec: The chart being rendered.

    Returns:
        bool: False if any of them has dates, or if there are none.

    """
    positions = [line.x for panel in spec.panels for line in panel.lines]
    positions += [bar.x for panel in spec.panels for bar in panel.bars]
    return bool(positions) and all(_is_row_numbers(x) for x in positions)


def _hovertemplate(hover: HoverSpec, *, row_numbers: bool = False) -> str:
    """Build a Plotly hovertemplate from a structural hover description.

    Args:
        hover: What the tooltip should say.
        row_numbers: Whether the heading shows a row number instead of a month.

    Returns:
        str: A hovertemplate string.

    """
    heading = "%{x}" if row_numbers else "%{x|%b %Y}"
    header = f"<b>{heading}</b><br>" if hover.date_header else ""
    value = f"%{{{hover.axis}:{_D3_FORMATS[hover.value_format]}}}"
    extra = "<extra></extra>" if hover.hide_extra else ""
    return f"{header}{hover.label}: {hover.prefix}{value}{hover.suffix}{extra}"


def _scatter(line: LineSeries) -> go.Scatter:
    """Convert one line series into a Plotly scatter trace.

    Args:
        line: The series to draw.

    Returns:
        go.Scatter: The trace, styled per the series.

    """
    style: dict[str, object] = {}
    if line.color is not None:
        style["color"] = line.color
    style["width"] = line.width
    if line.dash is not None:
        style["dash"] = _DASHES[line.dash]

    fill: dict[str, object] = {}
    if line.fill:
        fill["fill"] = "tozeroy"
        if line.fill_color is not None:
            fill["fillcolor"] = line.fill_color

    grouping: dict[str, object] = {}
    if line.legend_group is not None:
        grouping["legendgroup"] = line.legend_group
    if line.show_legend is not None:
        grouping["showlegend"] = line.show_legend

    mode = "lines+markers" if line.markers else "lines"
    if line.marker_size is not None:
        grouping["marker"] = {"size": line.marker_size}

    trace = go.Scatter(x=line.x, y=line.y, mode=mode, name=line.name, line=style, **fill, **grouping)
    if line.hover is not None:
        trace.update(hovertemplate=_hovertemplate(line.hover, row_numbers=_is_row_numbers(line.x)))
    return trace


def _bar(bar: BarSeries) -> go.Bar:
    """Convert one bar series into a Plotly bar trace.

    Args:
        bar: The series to draw.

    Returns:
        go.Bar: The trace, with one colour per bar.

    """
    # A chart that names no colours takes Plotly's palette, and says nothing
    # about markers or opacity at all.
    styling: dict[str, object] = {}
    if bar.colors is not None:
        styling["marker"] = {"color": list(bar.colors), "line": _BAR_OUTLINE}
    if bar.opacity is not None:
        styling["opacity"] = bar.opacity
    if bar.legend_group is not None:
        styling["legendgroup"] = bar.legend_group
    if bar.show_legend is not None:
        styling["showlegend"] = bar.show_legend

    trace = go.Bar(x=bar.x, y=bar.y, name=bar.name, **styling)
    if bar.hover is not None:
        trace.update(hovertemplate=_hovertemplate(bar.hover, row_numbers=_is_row_numbers(bar.x)))
    return trace


def _histogram(hist: HistogramSeries) -> go.Histogram:
    """Convert one histogram series into a Plotly histogram trace.

    Args:
        hist: The series to bin and draw.

    Returns:
        go.Histogram: The trace.

    """
    binning: dict[str, object] = {} if hist.bins is None else {"nbinsx": hist.bins}
    trace = go.Histogram(
        x=hist.values,
        name=hist.name,
        marker_color=hist.color,
        opacity=hist.opacity,
        **binning,
    )
    if hist.hover is not None:
        trace.update(hovertemplate=_hovertemplate(hist.hover))
    return trace


def _box(box: BoxSeries) -> go.Box:
    """Convert one box-and-whisker series into a Plotly box trace.

    Args:
        box: The series to summarise.

    Returns:
        go.Box: The trace, showing outliers individually.

    """
    grouping: dict[str, object] = {"showlegend": box.show_legend}
    if box.legend_group is not None:
        grouping["legendgroup"] = box.legend_group

    trace = go.Box(y=box.values, name=box.name, marker_color=box.color, boxpoints="outliers", **grouping)
    if box.hover is not None:
        trace.update(hovertemplate=_hovertemplate(box.hover))
    return trace


def _heatmap(grid: HeatmapGrid) -> go.Heatmap:
    """Convert a value matrix into a Plotly heatmap trace.

    Args:
        grid: The matrix to draw.

    Returns:
        go.Heatmap: The trace, labelled cell by cell.

    """
    trace = go.Heatmap(
        x=list(grid.x_labels),
        y=list(grid.y_labels),
        z=[list(row) for row in grid.z],
        text=[list(row) for row in grid.text],
        texttemplate="%{text}",
        colorscale=_COLORSCALES[grid.colorscale],
        zmid=grid.zmid,
        zmin=grid.zmin,
        zmax=grid.zmax,
        showscale=True,
        colorbar={"title": grid.colorbar_title},
    )
    if grid.hover_label is not None:
        trace.update(hovertemplate=f"<b>%{{y}} %{{x}}</b><br>{grid.hover_label}: %{{text}}<extra></extra>")
    return trace


def _add_ref_line(fig: go.Figure, ref: RefLine, at: dict[str, int]) -> None:
    """Draw a fixed-value marker line onto *fig*.

    Args:
        fig: The figure to draw on.
        ref: The line to draw.
        at: Subplot position, empty for a single-panel figure.

    """
    # An unset dash is left unstated rather than sent as "solid": that would
    # add a property to the serialised shape which the chart never had.
    style: dict[str, object] = {"line_width": ref.width, "line_color": ref.color}
    if ref.dash is not None:
        style["line_dash"] = _DASHES[ref.dash]
    if ref.label is not None:
        style |= {
            "annotation_text": ref.label,
            "annotation_position": "top right",
            "annotation_font_size": ref.label_size,
        }

    if ref.orientation == "h":
        fig.add_hline(y=ref.value, **style, **at)
    else:
        fig.add_vline(x=ref.value, **style, **at)


def _add_band(fig: go.Figure, band: Band, at: dict[str, int]) -> None:
    """Draw a shaded vertical span onto *fig*.

    Args:
        fig: The figure to draw on.
        band: The span to draw.
        at: Subplot position, empty for a single-panel figure.

    """
    kwargs: dict[str, object] = {}
    if band.label is not None:
        kwargs = {
            "annotation_text": band.label,
            "annotation_position": "top left",
            "annotation_font_size": band.label_size,
        }
    fig.add_vrect(x0=band.x0, x1=band.x1, fillcolor=band.color, line_width=0, **kwargs, **at)


def _axis_kwargs(axis: Axis, *, vertical: bool = False) -> dict[str, object]:
    """Collect the axis properties a spec actually asked for.

    Only requested properties are returned. Emitting a default for an untouched
    property would change the serialised figure, which the fidelity snapshots
    would (correctly) flag.

    Args:
        axis: The axis configuration.
        vertical: Whether this is the y-axis, which decides what
            `~jquantstats._plots._spec.Axis.opposite_side` resolves to.

    Returns:
        dict[str, object]: Keyword arguments for ``update_xaxes`` /
        ``update_yaxes``.

    """
    kwargs: dict[str, object] = {}
    if axis.title is not None:
        kwargs["title_text"] = axis.title
    if axis.tick_prefix:
        kwargs["tickprefix"] = axis.tick_prefix
    if axis.tick_format is not None:
        kwargs["tickformat"] = _D3_FORMATS[axis.tick_format]
    if axis.log:
        kwargs["type"] = "log"
    if axis.kind is not None:
        kwargs["type"] = axis.kind
    if axis.dtick is not None:
        kwargs["dtick"] = axis.dtick
    if axis.opposite_side:
        kwargs["side"] = "right" if vertical else "top"
    return kwargs


def render_plotly(spec: FigureSpec) -> go.Figure:
    """Render *spec* as an interactive Plotly figure.

    Args:
        spec: The chart to draw. Must describe exactly one panel; multi-panel
            charts arrive with the dashboards.

    Returns:
        go.Figure: The rendered figure.

    """
    fig = _blank_figure(spec)
    positions = [_position(spec, index) for index in range(1, len(spec.panels) + 1)]
    for panel, at in zip(spec.panels, positions, strict=True):
        _draw_panel(fig, panel, at)

    # Layout first, then per-panel axes: the shared layout sets grid and axis
    # defaults across the whole figure, and a panel's own settings refine them.
    _apply_layout(fig, spec)
    for panel, at in zip(spec.panels, positions, strict=True):
        _apply_panel_axes(fig, panel, at)
    return fig


def _position(spec: FigureSpec, index: int) -> dict[str, int]:
    """Locate the *index*-th panel within the figure's subplot grid.

    Args:
        spec: The chart being rendered.
        index: One-based panel number.

    Returns:
        dict[str, int]: Row and column keyword arguments, empty for a
        single-panel figure, which has no grid to place anything in.

    """
    if spec.arrangement == "single":
        return {}
    if spec.arrangement == "stacked":
        return {"row": index, "col": 1}
    return {"row": 1, "col": index}


def _blank_figure(spec: FigureSpec) -> go.Figure:
    """Create the figure a spec's panels will be drawn onto.

    Args:
        spec: The chart being rendered.

    Returns:
        go.Figure: An empty figure, with a subplot grid when the spec has one.

    """
    if spec.arrangement == "single":
        return go.Figure()

    titles = [panel.title for panel in spec.panels]
    if spec.arrangement == "stacked":
        return make_subplots(
            rows=len(spec.panels),
            cols=1,
            shared_xaxes=spec.shared_x,
            row_heights=[panel.height_ratio for panel in spec.panels],
            subplot_titles=titles,
            vertical_spacing=spec.vertical_spacing,
        )
    return make_subplots(rows=1, cols=len(spec.panels), subplot_titles=titles, shared_yaxes=spec.shared_y)


def _draw_panel(fig: go.Figure, panel: Panel, at: dict[str, int]) -> None:
    """Draw one panel's marks onto *fig*.

    Args:
        fig: The figure to draw on.
        panel: The panel to draw.
        at: Subplot position, empty for a single-panel figure.

    """
    for line in panel.lines:
        fig.add_trace(_scatter(line), **at)
    for bar in panel.bars:
        fig.add_trace(_bar(bar), **at)
    for hist in panel.histograms:
        fig.add_trace(_histogram(hist), **at)
    for box in panel.boxes:
        fig.add_trace(_box(box), **at)
    if panel.heatmap is not None:
        fig.add_trace(_heatmap(panel.heatmap), **at)
    for ref in panel.ref_lines:
        _add_ref_line(fig, ref, at)
    for band in panel.bands:
        _add_band(fig, band, at)


def _apply_layout(fig: go.Figure, spec: FigureSpec) -> None:
    """Apply the figure-wide layout for *spec*'s chrome.

    Args:
        fig: The figure to lay out.
        spec: The chart being rendered.

    """
    if spec.chrome == "timeseries":
        with_range_selector = spec.date_range_selector and not _is_over_row_numbers(spec)
        _apply_base_layout(fig, spec.title, height=spec.height, with_range_selector=with_range_selector)
    elif spec.chrome == "panels":
        # Small multiples: the legend names the categories repeated in every
        # panel, so it sits a little clear of the subplot titles.
        fig.update_layout(
            title=spec.title,
            height=spec.height,
            plot_bgcolor="white",
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.05, "xanchor": "right", "x": 1},
        )
        # Horizontal rules help compare box heights across panels; vertical
        # ones would only clutter what is a categorical axis.
        fig.update_yaxes(showgrid=True, gridwidth=0.5, gridcolor="lightgrey")
        fig.update_xaxes(showgrid=False)
    elif spec.chrome == "plain":
        # One series that names itself in the title, so no legend; the grid
        # still helps read a value off the axes.
        fig.update_layout(
            title=spec.title,
            height=spec.height,
            plot_bgcolor="white",
            hovermode=spec.hover_mode,
        )
        fig.update_xaxes(showgrid=True, gridwidth=0.5, gridcolor="lightgrey")
        fig.update_yaxes(showgrid=True, gridwidth=0.5, gridcolor="lightgrey")
    else:
        # A matrix chart: colour encodes the value, so a legend would name
        # nothing and a shared-x hover has nothing to align. Only the title,
        # height and background are set.
        fig.update_layout(title=spec.title, height=spec.height, plot_bgcolor="white")

    if spec.width is not None:
        fig.update_layout(width=spec.width)
    _apply_figsize(fig, spec.figsize)
    if spec.bar_mode is not None:
        fig.update_layout(barmode=spec.bar_mode)


def _apply_panel_axes(fig: go.Figure, panel: Panel, at: dict[str, int]) -> None:
    """Apply one panel's axis configuration.

    Args:
        fig: The figure to configure.
        panel: The panel whose axes to configure.
        at: Subplot position, empty for a single-panel figure.

    """
    x_kwargs = _axis_kwargs(panel.xaxis)
    if x_kwargs:
        fig.update_xaxes(**x_kwargs, **at)
    y_kwargs = _axis_kwargs(panel.yaxis, vertical=True)
    if y_kwargs:
        fig.update_yaxes(**y_kwargs, **at)


def _date_range_selector() -> dict[str, Any]:
    """Return a standard Plotly date range-selector configuration.

    Returns:
        A dict suitable for ``xaxis.rangeselector``.

    """
    return {
        "buttons": [
            {"count": 6, "label": "6m", "step": "month", "stepmode": "backward"},
            {"count": 1, "label": "1y", "step": "year", "stepmode": "backward"},
            {"count": 3, "label": "3y", "step": "year", "stepmode": "backward"},
            {"step": "year", "stepmode": "todate", "label": "YTD"},
            {"step": "all", "label": "All"},
        ]
    }


def _apply_base_layout(
    fig: go.Figure,
    title: str,
    height: int | None = 600,
    with_range_selector: bool = True,
) -> go.Figure:
    """Apply the standard jquantstats Plotly layout to a figure.

    Sets white background, light-grey grid, horizontal legend, and an
    optional date range-selector on the primary x-axis.

    Args:
        fig: The Plotly figure to style in-place.
        title: Chart title.
        height: Figure height in pixels. Defaults to 600. None leaves the
            height unset, which Plotly treats as "size to the container".
        with_range_selector: Attach a date range-selector to ``xaxis``.
            Defaults to True.

    Returns:
        The same figure, mutated in-place and returned for chaining.

    """
    layout_kw: dict[str, Any] = {
        "title": title,
        "height": height,
        "hovermode": "x unified",
        "plot_bgcolor": "white",
        "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
    }
    if with_range_selector:
        layout_kw["xaxis"] = {
            "rangeselector": _date_range_selector(),
            "rangeslider": {"visible": False},
            "type": "date",
        }
    fig.update_layout(**layout_kw)
    fig.update_xaxes(showgrid=True, gridwidth=0.5, gridcolor="lightgrey")
    fig.update_yaxes(showgrid=True, gridwidth=0.5, gridcolor="lightgrey")
    return fig


def _apply_figsize(fig: go.Figure, figsize: tuple[int, int] | None) -> go.Figure:
    """Apply optional ``(width, height)`` figure size to Plotly layout."""
    if figsize is not None:
        fig.update_layout(width=figsize[0], height=figsize[1])
    return fig
