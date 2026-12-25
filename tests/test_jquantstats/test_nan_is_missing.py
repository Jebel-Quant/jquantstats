"""A NaN in the input counts as a missing value, like null (issue #1155)."""

from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import pandas as pd
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from jquantstats import Data
from jquantstats.exceptions import NullsInReturnsError

N = 300
DATES = [date(2023, 1, 1) + timedelta(days=i) for i in range(N)]


def _frame(bad: float | None, name: str = "A", seed: int = 1) -> pl.DataFrame:
    """Return random returns with *bad* in row 50."""
    values = np.random.default_rng(seed).normal(0.001, 0.01, N).tolist()
    values[50] = bad
    return pl.DataFrame({"date": DATES, name: values})


WITH_NAN = Data.from_returns(_frame(math.nan), benchmark=_frame(math.nan, "M", 2))
WITH_NULL = Data.from_returns(_frame(None), benchmark=_frame(None, "M", 2))


def _value(data: Data, metric: str) -> dict[str, object] | None:
    """Return the value of *metric*, or None if it is not a dict or needs arguments."""
    try:
        value = getattr(data.stats, metric)()
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) and all(isinstance(v, int | float) for v in value.values()) else None


METRICS = [
    name
    for name in dir(type(WITH_NULL.stats))
    if not name.startswith(("_", "montecarlo")) and _value(WITH_NULL, name) is not None
]


def test_the_comparison_covers_the_metrics() -> None:
    """The list is found automatically, so make sure that it is not empty."""
    assert len(METRICS) > 40
    assert {"max_drawdown", "win_rate", "sharpe", "tail_ratio"} <= set(METRICS)


@pytest.mark.parametrize("metric", METRICS)
def test_nan_and_null_give_the_same_metric(metric: str) -> None:
    """A NaN neither hides a drawdown nor counts as a gain."""
    assert _value(WITH_NAN, metric) == pytest.approx(_value(WITH_NULL, metric), nan_ok=True)


def test_direct_construction() -> None:
    """Data(...) follows the same rule as the constructors."""
    frame = _frame(math.nan)
    data = Data(returns=frame.select("A"), index=frame.select("date"), benchmark=frame.select(M="A"))
    assert data.returns["A"][50] is None
    assert data.benchmark["M"][50] is None


@pytest.mark.parametrize("build", [Data.from_returns, Data.from_prices])
def test_null_strategy_covers_nan(build) -> None:
    """Raise reports a NaN, and drop removes its date."""
    frame = _frame(math.nan).with_columns(pl.col("A") + 2.0)
    with pytest.raises(NullsInReturnsError, match="'A'"):
        build(frame, null_strategy="raise")
    dropped = build(frame, null_strategy="drop")
    assert DATES[50] not in dropped.index["date"].to_list()
    assert dropped.returns["A"].is_finite().all()


def test_forward_fill_covers_nan() -> None:
    """The last return replaces a NaN."""
    returns = Data.from_returns(_frame(math.nan), null_strategy="forward_fill").returns["A"]
    assert returns[50] == returns[49]


def test_pandas_nan() -> None:
    """Pandas marks missing values with NaN."""
    frame = _frame(math.nan)
    data = Data.from_returns(pd.DataFrame({"date": pd.to_datetime(DATES), "A": frame["A"].to_list()}))
    assert_frame_equal(data.returns, WITH_NULL.returns)


@pytest.mark.parametrize("rf", [math.nan, math.inf])
@pytest.mark.parametrize("build", [Data.from_returns, Data.from_prices])
def test_rate_must_be_finite(build, rf: float) -> None:
    """A NaN rate would turn every return into a missing one."""
    with pytest.raises(ValueError, match="rf must be finite"):
        build(_frame(0.01).with_columns(pl.col("A") + 2.0), rf=rf)
