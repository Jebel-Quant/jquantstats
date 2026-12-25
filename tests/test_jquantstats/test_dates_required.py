"""Methods that need dates say so when the data has only row numbers (issue #1216)."""

from __future__ import annotations

import logging
from collections.abc import Callable

import numpy as np
import polars as pl
import pytest

from jquantstats import Data, Portfolio
from jquantstats.exceptions import DatesRequiredError, MissingDateColumnError

N = 300
RETURNS = np.random.default_rng(1).normal(0, 0.01, (N, 2))
DATA = Data(
    returns=pl.DataFrame({"A": RETURNS[:, 0]}),
    benchmark=pl.DataFrame({"B": RETURNS[:, 1]}),
    index=pl.DataFrame({"row": range(N)}),
)
PORTFOLIO = Portfolio.from_cash_position(
    pl.DataFrame({"A": 100 * np.cumprod(1 + RETURNS[:, 0])}), pl.DataFrame({"A": [1000.0] * N}), aum=1e5
)

CALLS: dict[str, Callable[[Data], object]] = {
    "monthly_returns": lambda data: data.stats.monthly_returns(),
    "distribution": lambda data: data.stats.distribution(),
    "expected_return": lambda data: data.stats.expected_return(aggregate="monthly"),
    "resample": lambda data: data.resample("1mo"),
    "group_returns": lambda data: data.utils.group_returns("1mo"),
    "plots monthly_heatmap": lambda data: data.plots.monthly_heatmap(),
    "plots yearly_returns": lambda data: data.plots.yearly_returns(),
    "plots monthly_returns": lambda data: data.plots.monthly_returns(),
    "plots distribution": lambda data: data.plots.distribution(),
    "plots snapshot": lambda data: data.plots.snapshot(),
}


@pytest.mark.parametrize("data", [DATA, PORTFOLIO.data], ids=["data", "portfolio"])
@pytest.mark.parametrize(("name", "call"), CALLS.items(), ids=CALLS.keys())
def test_the_error_names_the_method(name: str, call: Callable[[Data], object], data: Data) -> None:
    """The error is also a ValueError and the MissingDateColumnError of before."""
    with pytest.raises(DatesRequiredError, match=r"needs dates, but the data has none") as caught:
        call(data)
    assert str(caught.value).startswith(name.removeprefix("plots "))
    assert isinstance(caught.value, MissingDateColumnError)
    assert isinstance(caught.value, ValueError)


def test_compare_needs_dates_only_to_aggregate() -> None:
    """Without an aggregate it compares the rows."""
    assert DATA.stats.compare()["A"].height == N
    with pytest.raises(DatesRequiredError, match="compare with an aggregate"):
        DATA.stats.compare(aggregate="ME")


def test_expected_return_per_row_needs_no_dates() -> None:
    """Only the aggregated figure depends on the calendar."""
    assert DATA.stats.expected_return()["A"] == pytest.approx(np.prod(1 + RETURNS[:, 0]) ** (1 / N) - 1)


def test_reports_still_work(caplog: pytest.LogCaptureFixture) -> None:
    """Rows that need dates are left blank, and nothing is logged as a failure."""
    with caplog.at_level(logging.ERROR), pytest.warns(UserWarning, match="Index is not temporal"):
        assert "Expected Daily" in DATA.reports.full()
    metrics = DATA.reports.metrics(mode="full")
    expected = metrics.filter(pl.col("Metric").str.starts_with("Expected "))
    values = dict(zip(expected["Metric"], expected["A"], strict=True))
    assert values["Expected Daily"] is not None
    assert values.get("Expected Monthly") is None
    assert values.get("Expected Yearly") is None
    assert "<html" in PORTFOLIO.report.to_html()
    assert not caplog.records
