"""All methods that aggregate returns accept the same frequency names (issue #1212)."""

from __future__ import annotations

import itertools
from collections.abc import Callable
from datetime import date

import numpy as np
import polars as pl
import pytest

from jquantstats import Data

DAYS = pl.date_range(date(2022, 1, 1), date(2023, 12, 31), eager=True)
RETURNS = np.random.default_rng(3).normal(-0.001, 0.01, (len(DAYS), 2))
DATA = Data.from_returns(
    pl.DataFrame({"date": DAYS, "A": RETURNS[:, 0]}), benchmark=pl.DataFrame({"date": DAYS, "B": RETURNS[:, 1]})
)

NAMES = {
    "W": ["weekly", "1w", "Weekly"],
    "ME": ["monthly", "1mo", "MONTHLY"],
    "QE": ["quarterly", "3mo", "1q"],
    "YE": ["yearly", "annual", "1y"],
}

STATS: dict[str, Callable[[str], object]] = {
    "gain_to_pain_ratio": lambda name: DATA.stats.gain_to_pain_ratio(aggregate=name),
    "expected_return": lambda name: DATA.stats.expected_return(aggregate=name),
    "compare": lambda name: DATA.stats.compare(aggregate=name)["A"].rows(),
}
UTILS: dict[str, Callable[[str], object]] = {
    "group_returns": lambda name: DATA.utils.group_returns(name).rows(),
    "aggregate_returns": lambda name: DATA.utils.aggregate_returns(name).rows(),
    "resample": lambda name: DATA.resample(name).all.rows(),
}
METHODS = STATS | UTILS


@pytest.mark.parametrize("call", METHODS.values(), ids=METHODS.keys())
def test_every_name_gives_the_same_result(call: Callable[[str], object]) -> None:
    """And each frequency gives a different one."""
    results = []
    for name, others in NAMES.items():
        expected = call(name)
        for other in others:
            assert call(other) == pytest.approx(expected) if isinstance(expected, dict) else call(other) == expected
        results.append(expected)
    assert all(a != b for a, b in itertools.pairwise(results))


@pytest.mark.parametrize("name", ["bogus", "M", "", "mo", "1x"])
@pytest.mark.parametrize("call", METHODS.values(), ids=METHODS.keys())
def test_unknown_names_are_rejected(call: Callable[[str], object], name: str) -> None:
    """The error lists what is accepted."""
    with pytest.raises(ValueError, match=r"must be one of .*'ME'.*'monthly'.*'1mo'.*got") as caught:
        call(name)
    assert repr(name) in str(caught.value)


@pytest.mark.parametrize("call", UTILS.values(), ids=UTILS.keys())
def test_other_intervals_still_work(call: Callable[[str], object]) -> None:
    """Days and intervals of any length are possible where whole frames are returned."""
    assert call("daily") == call("1d")
    assert len(call("1d")) == len(DAYS)  # type: ignore[arg-type]
    assert len(call("2w")) < len(call("1w"))  # type: ignore[arg-type]
    assert len(call("2mo")) < len(call("1mo"))  # type: ignore[arg-type]
