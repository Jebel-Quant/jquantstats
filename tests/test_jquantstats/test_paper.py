"""The paper names existing methods, and its code listings run."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from jquantstats import CostModel, Data, Portfolio

PAPER = (Path(__file__).parents[2] / "docs" / "paper" / "jquantstats.tex").read_text(encoding="utf-8")
LISTINGS = re.findall(r"\\begin\{lstlisting\}\[[^\n]*\]\n(.*?)\\end\{lstlisting\}", PAPER, flags=re.DOTALL)


@pytest.fixture
def frames(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, pl.DataFrame]:
    """Write the CSV files of the complete example and return the frames of the shorter ones."""
    rng = np.random.default_rng(0)
    dates = pl.date_range(date(2023, 1, 2), date(2024, 12, 31), eager=True).alias("date")
    n = len(dates)

    def table(values: np.ndarray, *names: str) -> pl.DataFrame:
        return pl.DataFrame({"date": dates, **{name: values[:, i] for i, name in enumerate(names)}})

    prices = table(100 * np.cumprod(1 + rng.normal(0.0005, 0.01, (n, 2)), axis=0), "AAPL", "XOM")
    positions = table(rng.uniform(1e6, 5e6, (n, 2)), "AAPL", "XOM")
    benchmark = table(rng.normal(0.0004, 0.01, (n, 1)), "SPX")
    monkeypatch.chdir(tmp_path)
    prices.write_csv("prices.csv")
    positions.write_csv("positions.csv")
    benchmark.write_csv("benchmark.csv")
    returns = prices.select("date", pl.col("AAPL").pct_change()).drop_nulls()
    return {"prices": prices, "positions": positions, "returns": returns, "benchmark": benchmark}


def test_listings_run(frames: dict[str, pl.DataFrame], tmp_path: Path) -> None:
    """Every listing runs, in the order of the paper."""
    assert len(LISTINGS) == 5
    namespace: dict[str, object] = dict(frames)
    for listing in LISTINGS:
        exec(compile(listing, "<paper>", "exec"), namespace)  # noqa: S102  # nosec B102
    assert {path.name for path in tmp_path.glob("*.html")} == {"snapshot.html", "costs.html", "report.html"}


def test_api_reference_names_exist() -> None:
    """The tables of the appendix and of the charts list only what the library has."""
    portfolio, rest = PAPER.split(r"\appendix")[1].split(r"\subsection{Stats Facade")
    stats, costs = rest.split(r"\subsection{CostModel")
    charts = PAPER.split(r"\subsection{Portfolio Plots}")[1].split(r"\end{tabular}")[0]
    prices = pl.DataFrame({"A": [1.0, 2.0, 3.0]})
    pf = Portfolio.from_position(prices, prices, aum=100.0)
    data = Data.from_returns(pl.DataFrame({"row": [0, 1, 2], "A": [0.1, 0.2, 0.3]}), date_col="row")
    for text, owner, pattern in (
        (portfolio, type(pf), r"\\texttt\{\.([a-z\\_]+)"),
        (stats, type(data.stats), r"\\texttt\{\.([a-z\\_]+)"),
        (costs, CostModel, r"\\texttt\{CostModel\.([a-z\\_]+)"),
        (charts, type(pf.plots), r"\n\\texttt\{([a-z\\_]+)"),
    ):
        names = [name.replace("\\", "") for name in re.findall(pattern, text)]
        assert names
        assert [name for name in names if not hasattr(owner, name)] == []
