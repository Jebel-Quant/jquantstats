"""The HTML reports show dates without a time unless the data has times (issue #1215)."""

from __future__ import annotations

import re
from datetime import date
from html.parser import HTMLParser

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


class _VisibleText(HTMLParser):
    """Collect the texts of a page, without those of the scripts that draw the charts."""

    def __init__(self, page: str) -> None:
        """Read the whole page."""
        super().__init__()
        self.in_script = False
        self.texts: list[str] = []
        self.feed(page)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Remember that a script starts."""
        self.in_script = tag == "script"

    def handle_endtag(self, tag: str) -> None:
        """No script contains another element, so any end tag ends it."""
        self.in_script = False

    def handle_data(self, data: str) -> None:
        """Keep the text unless it is a script."""
        if not self.in_script:
            self.texts.append(data)


def _reports(dates: pl.Expr) -> list[list[str]]:
    """Return the visible texts of both reports."""
    index = pl.DataFrame([DAYS]).select(dates)
    data = Data.from_returns(index.with_columns(RETURNS))
    prices = index.with_columns(100 * (1 + RETURNS).cum_prod())
    portfolio = Portfolio.from_cash_position(prices, index.with_columns(A=pl.lit(1000.0)), aum=1e4)
    return [_VisibleText(page).texts for page in (data.reports.full(), portfolio.report.to_html())]


@pytest.mark.parametrize("dates", MIDNIGHTS.values(), ids=MIDNIGHTS.keys())
def test_midnights_are_shown_as_dates(dates: pl.Expr) -> None:
    """In the period line, the footer and the drawdown table."""
    data_report, portfolio_report = _reports(dates)
    for texts in (data_report, portfolio_report):
        assert any("2024-01-01 → 2024-04-09 " in text for text in texts)
        assert not any("00:00" in text for text in texts)
    drawdown_dates = [text for text in data_report if text.startswith("2024-") and "→" not in text]
    assert drawdown_dates
    assert all(re.fullmatch(r"2024-\d\d-\d\d", text) for text in drawdown_dates)


def test_other_times_are_kept() -> None:
    """One time that is not midnight is enough to show all of them."""
    last_day_at_four = DATETIMES + pl.when(pl.col("date") == DAYS[-1]).then(pl.duration(hours=16)).otherwise(
        pl.duration(hours=0)
    )
    data_report, portfolio_report = _reports(last_day_at_four)
    for texts in (data_report, portfolio_report):
        assert any("2024-01-01 00:00:00 → 2024-04-09 16:00:00 " in text for text in texts)
    assert any(re.fullmatch(r"2024-\d\d-\d\d 00:00:00", text) for text in data_report)
