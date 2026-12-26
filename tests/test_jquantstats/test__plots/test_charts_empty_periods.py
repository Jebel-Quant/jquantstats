"""Charts leave periods without returns empty instead of showing 0% (issue #1211)."""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import date

import numpy as np
import polars as pl
import pytest

from jquantstats import Data
from jquantstats._plots._spec import FigureSpec
from jquantstats._plots._specs import (
    data_snapshot_spec,
    distribution_spec,
    montecarlo_distribution_spec,
    montecarlo_spec,
    monthly_heatmap_spec,
    monthly_returns_spec,
    yearly_returns_spec,
)

DAYS = pl.date_range(date(2022, 1, 1), date(2023, 12, 31), eager=True)
ROWS = len(DAYS)
RETURNS = np.random.default_rng(8).normal(0.001, 0.01, (ROWS, 2)).tolist()

# The second year, or most of it, has no returns; or the first one.
SPANS = {"starts late": (400, ROWS), "ends early": (0, 330)}
spans = pytest.mark.parametrize("span", SPANS.values(), ids=SPANS.keys())


def _data(span: tuple[int, int], *, cut: bool = False) -> Data:
    """Return A with returns in *span* only, and B with all of them; or both *cut* to the span."""
    start, end = span
    frame = pl.DataFrame(
        {
            "date": DAYS,
            "A": [row[0] if start <= i < end else None for i, row in enumerate(RETURNS)],
            "B": [row[1] for row in RETURNS],
        }
    )
    return Data.from_returns(frame[start:end] if cut else frame)


def _known(values: object) -> list[float]:
    """Return the values that are drawn."""
    return [float(v) for v in values if v is not None and not math.isnan(v)]  # type: ignore[attr-defined]


def _bars(spec: FigureSpec) -> list[float]:
    """Return the bars of A in the last panel."""
    return _known(next(bar for bar in spec.panels[-1].bars if bar.name == "A").y)


@spans
@pytest.mark.parametrize("compounded", [True, False])
def test_bars(span: tuple[int, int], compounded: bool) -> None:
    """Only periods with returns have a bar."""
    for spec in (monthly_returns_spec, yearly_returns_spec):
        assert _bars(spec(_data(span), "T", compounded)) == pytest.approx(
            _bars(spec(_data(span, cut=True), "T", compounded))
        )


@spans
def test_dashboard(span: tuple[int, int]) -> None:
    """The monthly panel follows the same rule."""
    expected = _bars(data_snapshot_spec(_data(span, cut=True), log_scale=False))
    assert _bars(data_snapshot_spec(_data(span), log_scale=False)) == pytest.approx(expected)


@spans
@pytest.mark.parametrize("compounded", [True, False])
def test_heatmap(span: tuple[int, int], compounded: bool) -> None:
    """Months without returns are empty cells without a label."""
    grid, cut = (
        monthly_heatmap_spec(_data(span, cut=c), "T", compounded, "A").panels[0].heatmap for c in (False, True)
    )
    assert _known(v for row in grid.z for v in row) == pytest.approx(_known(v for row in cut.z for v in row))
    assert [t for row in grid.text for t in row if t] == [t for row in cut.text for t in row if t]


@spans
@pytest.mark.parametrize("compounded", [True, False])
def test_distribution(span: tuple[int, int], compounded: bool) -> None:
    """The boxes hold no zeros for empty periods."""
    boxes, cut = (distribution_spec(_data(span, cut=c), "T", compounded).panels[0].boxes for c in (False, True))
    for box, expected in zip(boxes, cut, strict=True):
        assert sorted(box.values) == pytest.approx(sorted(expected.values))


@spans
def test_montecarlo_paths(span: tuple[int, int]) -> None:
    """The paths of A lie on its own dates, and the observed one uses its last returns."""
    lines, cut = (montecarlo_spec(_data(span, cut=c), 3, 100, "T", None).panels[0].lines for c in (False, True))
    for line, expected in zip(lines, cut, strict=True):
        if line.name.startswith("A"):
            assert list(line.x) == list(expected.x)
            assert list(line.y) == pytest.approx(list(expected.y))
            assert len(line.y) == 100


@spans
@pytest.mark.parametrize("metric", ["drawdown", "cagr"])
def test_montecarlo_marker(span: tuple[int, int], metric: str) -> None:
    """The marker of A is calculated from its last returns."""
    marker, cut = (
        montecarlo_distribution_spec(_data(span, cut=c), 5, 100, metric, "T", None).panels[0].ref_lines[0].value
        for c in (False, True)
    )
    assert marker == pytest.approx(cut, rel=1e-2)


def test_montecarlo_of_a_short_stream() -> None:
    """The simulated paths are no longer than the observed one."""
    lines = montecarlo_spec(_data((0, 20)), 2, 100, "T", None).panels[0].lines
    assert [(len(line.x), len(line.y)) for line in lines if line.name.startswith("A")] == [(20, 20)] * 3


@spans
@pytest.mark.parametrize("backend", ["plotly", "matplotlib"])
def test_both_backends_draw_them(span: tuple[int, int], backend: str) -> None:
    """Empty bars and cells do not raise."""
    plots = _data(span).plots
    charts: list[Callable[..., object]] = [
        plots.monthly_returns,
        plots.yearly_returns,
        plots.monthly_heatmap,
        plots.snapshot,
        plots.distribution,
        plots.montecarlo,
    ]
    for chart in charts:
        assert chart(backend=backend) is not None
