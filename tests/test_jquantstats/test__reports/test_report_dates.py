"""The HTML reports show dates without a time unless the data has times (issue #1215)."""

from __future__ import annotations

import re
from datetime import date

import polars as pl
import pytest

from jquantstats import Data, Portfolio

DAYS = pl.date_range(date(2024, 1, 1), date(2024, 4, 9), eager=True).alias("date")
RETURNS = pl.Series("A", [0.02, -0.01, -0.02, 0.015] * 25)
DATETIMES = pl.col("date").cast(pl.Datetime("us"))

MIDNIGHTS = {
    "date": pl.col("date"),
    "datetime": DATETIMES,
    "nanoseconds": pl.col("date").cast(pl.Datetime("ns")),
    "time zone": DATETIMES.dt.replace_time_zone("America/New_York"),
}


def _reports(dates: pl.Expr) -> list[str]:
    """Return the text of both reports, without the charts."""
    index = pl.DataFrame([DAYS]).select(dates)
    data = Data.from_returns(index.with_columns(RETURNS))
    prices = index.with_columns(100 * (1 + RETURNS).cum_prod())
    portfolio = Portfolio.from_cash_position(prices, index.with_columns(A=pl.lit(1000.0)), aum=1e4)
    pages = [data.reports.full(), portfolio.report.to_html()]
    return [re.sub(r"<script.*?</script>", "", page, flags=re.DOTALL) for page in pages]


@pytest.mark.parametrize("dates", MIDNIGHTS.values(), ids=MIDNIGHTS.keys())
def test_midnights_are_shown_as_dates(dates: pl.Expr) -> None:
    """In the period line, the footer and the drawdown table."""
    for page in _reports(dates):
        assert "2024-01-01 → 2024-04-09 " in page
        assert "00:00" not in page
    drawdown_dates = re.findall(r"<td>(2024[^<]*)</td>", _reports(dates)[0])
    assert drawdown_dates
    assert all(re.fullmatch(r"2024-\d\d-\d\d", text) for text in drawdown_dates)


def test_other_times_are_kept() -> None:
    """One time that is not midnight is enough to show all of them."""
    last_day_at_four = DATETIMES + pl.when(pl.col("date") == DAYS[-1]).then(pl.duration(hours=16)).otherwise(
        pl.duration(hours=0)
    )
    for page in _reports(last_day_at_four):
        assert "2024-01-01 00:00:00 → 2024-04-09 16:00:00 " in page
    assert re.search(r"<td>2024-\d\d-\d\d 00:00:00</td>", _reports(last_day_at_four)[0])
