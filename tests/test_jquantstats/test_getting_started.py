"""Run the getting-started page and check the results it documents (#1254).

The Python blocks run in the order of the page, sharing their variables as they
do for a reader. Tabs are alternatives: each one runs, and the page continues
with the variables of the first. A comment behind an expression that names a result is compared
with the real one: ``# pl.DataFrame: a | b`` with its type and columns, and
``# {'returns': 1.34}`` with its keys. The numbers are only examples.
"""

from __future__ import annotations

import ast
import re
import textwrap
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
import polars as pl
import pytest

import jquantstats as jqs

pytest.importorskip("matplotlib")
pd = pytest.importorskip("pandas")

_PAGE = Path(__file__).absolute().parent.parent.parent / "docs" / "getting_started.md"
_BLOCK = re.compile(r"^( *)```python\n(.*?)^\1```", re.DOTALL | re.MULTILINE)
_FRAME = re.compile(r"pl\.DataFrame: (.+)")
_DICT = re.compile(r"\{.*?\}")


def _sample_data() -> dict[str, Any]:
    """Return the variables that the page uses without defining them."""
    dates = [date(2020, 1, 1) + timedelta(days=i) for i in range(100)]
    moves = np.random.default_rng(1).normal(0.001, 0.01, (100, 2))
    prices = pl.DataFrame({"date": dates, "AAPL": 75 * np.cumprod(1 + moves[:, 0]), "MSFT": 160 + moves[:, 1]})
    units = prices.with_columns(AAPL=pl.lit(100.0), MSFT=pl.lit(50.0))
    return {
        "pf": jqs.Portfolio.from_position(prices=prices, position=units, aum=1_000_000),
        "prices_df": prices,
        "returns_pd": pd.Series(moves[:, 0], index=pd.DatetimeIndex(dates, name="Date")),
        # Used together with the three prices that the page defines.
        "shares_df": units.filter(pl.col("date") == date(2020, 1, 2)),
        "risk_df": units.filter(pl.col("date") == date(2020, 1, 2)),
        "weights_df": pl.DataFrame({"date": [date(2020, 1, 2)], "AAPL": [0.5], "MSFT": [0.3]}),
    }


def _blocks(page: str) -> list[tuple[str, bool]]:
    """Return the Python blocks of the page, and whether each is a further tab of a group."""
    blocks, end = [], 0
    for match in _BLOCK.finditer(page):
        between = [line for line in page[end : match.start()].splitlines() if line.strip()]
        further_tab = bool(match[1]) and all(line.startswith("===") for line in between)
        blocks.append((textwrap.dedent(match[2]), further_tab))
        end = match.end()
    return blocks


def _documented_results(block: str) -> list[tuple[str, str]]:
    """Return the expressions of a block with the results their comments describe."""
    found = []
    for line in block.splitlines():
        code, _, comment = line.partition("  # ")
        expression = re.sub(r"^print\((.*)\)$", r"\1", code)
        if _FRAME.match(comment) or _DICT.match(comment):
            try:
                ast.parse(expression, mode="eval")
            except SyntaxError:
                continue  # an argument of a call, not a result
            found.append((expression, comment))
    return found


def _check(result: Any, comment: str) -> None:
    """Compare a result with the type, columns or keys in its comment."""
    if frame := _FRAME.match(comment):
        assert isinstance(result, pl.DataFrame)
        columns = frame[1].split(" | ")
        if "..." in columns:
            gap = columns.index("...")
            assert result.columns[:gap] == columns[:gap]
            assert result.columns[gap + 1 - len(columns) :] == columns[gap + 1 :]
        else:
            assert result.columns == columns
    else:
        documented = _DICT.match(comment)
        assert documented is not None
        assert list(result) == list(ast.literal_eval(documented[0]))


def test_page_runs_and_documents_the_real_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every block runs, and every documented type, column and key is the real one."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(go.Figure, "show", lambda self: None)  # would open a browser
    names = _sample_data()
    checked = []
    try:
        for block, further_tab in _blocks(_PAGE.read_text(encoding="utf-8")):
            scope = dict(names) if further_tab else names
            exec(compile(block, str(_PAGE), "exec"), scope)  # noqa: S102 — our own documentation
            for expression, comment in _documented_results(block):
                _check(eval(expression, scope), comment)  # noqa: S307
                checked.append(expression)
    finally:
        jqs.set_plot_backend("plotly")  # the page changes it and could fail before it changes it back
    assert {"pf.returns", "pf.stats.sharpe()", "data.stats.annual_breakdown()", "pf_t1.stats.sharpe()"} <= set(checked)


@pytest.mark.parametrize(
    ("result", "comment"),
    [
        (pl.Series([1.0]), "pl.DataFrame: returns"),
        (pl.DataFrame({"a": [1]}), "pl.DataFrame: b"),
        (pl.DataFrame({"a": [1], "b": [1], "c": [1]}), "pl.DataFrame: a | ... | b"),
        ({"returns": 1.0}, "{'portfolio': 1.34}"),
    ],
)
def test_checker_detects_a_wrong_result(result: Any, comment: str) -> None:
    """A wrong type, column or key fails the check."""
    with pytest.raises(AssertionError):
        _check(result, comment)
