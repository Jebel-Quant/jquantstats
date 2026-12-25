"""``drawdowns_periods`` draws streams with missing returns (issue #1207)."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import polars as pl
import pytest

from jquantstats import Data
from jquantstats._plots._specs._drawdown import drawdowns_periods_spec

ROWS = 120
DAYS = pl.date_range(date(2024, 1, 1), date(2024, 4, 29), eager=True)
RETURNS = np.random.default_rng(2).normal(0.0, 0.01, ROWS).tolist()
MISSING = {
    "none": set(),
    "start": set(range(30)),
    "middle": {40, 41, 77},
    "end": set(range(90, ROWS)),
    "everywhere": {0, 1, 50, 118, 119},
}


def _data(missing: set[int], empty: float | None = None) -> Data:
    """Return one stream that is empty on the *missing* rows."""
    values = [empty if row in missing else value for row, value in enumerate(RETURNS)]
    return Data.from_returns(pl.DataFrame({"date": DAYS, "A": pl.Series(values, dtype=pl.Float64)}))


@pytest.mark.parametrize("empty", [None, math.nan])
@pytest.mark.parametrize("missing", MISSING.values(), ids=MISSING.keys())
def test_shows_the_periods_of_drawdown_details(missing: set[int], empty: float | None) -> None:
    """Start, end and depth are the same, worst first."""
    data = _data(missing, empty)
    details = data.stats.drawdown_details()["A"].sort("max_drawdown", maintain_order=True).head(4)
    last = max(row for row in range(ROWS) if row not in missing)
    bands = drawdowns_periods_spec(data, n=4, title="T", asset=None).panels[0].bands
    assert len(bands) == 4
    assert [band.x0 for band in bands] == details["start"].to_list()
    assert [band.x1 for band in bands] == details["end"].fill_null(DAYS[last]).to_list()
    depths = [f"#{i} {depth:.1%}" for i, depth in enumerate(details["max_drawdown"], start=1)]
    assert [band.label for band in bands] == depths


@pytest.mark.parametrize("backend", ["plotly", "matplotlib"])
@pytest.mark.parametrize("missing", MISSING.values(), ids=MISSING.keys())
def test_both_backends_draw_it(missing: set[int], backend: str) -> None:
    """The chart does not raise."""
    assert _data(missing).plots.drawdowns_periods(backend=backend) is not None


def test_the_curve_is_empty_where_the_returns_are() -> None:
    """A missing return is not drawn as a flat line."""
    curve = drawdowns_periods_spec(_data({0, 50}), n=1, title="T", asset=None).panels[0].lines[0].y
    assert [row for row, value in enumerate(curve) if value is None] == [0, 50]


def test_a_stream_without_any_return_has_no_periods() -> None:
    """There is nothing to shade."""
    assert drawdowns_periods_spec(_data(set(range(ROWS))), n=3, title="T", asset=None).panels[0].bands == ()
