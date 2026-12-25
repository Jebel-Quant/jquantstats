"""Library errors survive pickling, so they work across processes (issue #1225)."""

from __future__ import annotations

import copy
import inspect
import multiprocessing
import pickle
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from datetime import date

import polars as pl
import pytest

from jquantstats import Portfolio, exceptions
from jquantstats.exceptions import AssetMismatchError, JQuantStatsError, MissingBackendError

ERRORS = [
    cls for _, cls in inspect.getmembers(exceptions, inspect.isclass) if issubclass(cls, exceptions.JQuantStatsError)
]


def _pickled(error: JQuantStatsError) -> JQuantStatsError:
    """Return the error as it arrives in another process."""
    return pickle.loads(pickle.dumps(error))  # noqa: S301 - the test's own data, not untrusted input


ROUND_TRIPS: dict[str, Callable[[JQuantStatsError], JQuantStatsError]] = {
    "pickle": _pickled,
    "copy": copy.copy,
    "deepcopy": copy.deepcopy,
}


def _example(cls: type[JQuantStatsError]) -> JQuantStatsError:
    """Create an error of any class, with the first kind of value that its constructor accepts."""
    _, *arguments = inspect.signature(cls.__init__).parameters.values()  # without self
    parameters = [p for p in arguments if p.kind is p.POSITIONAL_OR_KEYWORD]
    for value in ("x", 1, ["x"], date(2024, 1, 1)):
        try:
            return cls(*[value] * len(parameters))
        except (TypeError, ValueError, AttributeError):
            continue
    pytest.fail(f"no example for {cls.__name__}; add a kind of value that its constructor accepts")


@pytest.mark.parametrize("round_trip", ROUND_TRIPS.values(), ids=ROUND_TRIPS.keys())
@pytest.mark.parametrize("cls", ERRORS)
def test_nothing_is_lost(
    cls: type[JQuantStatsError], round_trip: Callable[[JQuantStatsError], JQuantStatsError]
) -> None:
    """The type, the message and all attributes stay the same."""
    error = _example(cls)
    error.add_note("while loading fund A")
    restored = round_trip(error)
    assert type(restored) is cls
    assert str(restored) == str(error)
    assert restored.args == error.args
    assert vars(restored) == vars(error)


def test_the_message_of_an_import_error_is_kept() -> None:
    """ImportError has a separate field for it."""
    error = MissingBackendError("matplotlib", "mpl")
    restored = _pickled(error)
    assert isinstance(restored, MissingBackendError)
    assert restored.msg == error.msg


def _final_nav(position_column: str) -> float:
    """Build a small portfolio, which fails unless the position is in asset A."""
    dates = [date(2024, 1, 1), date(2024, 1, 2)]
    prices = pl.DataFrame({"date": dates, "A": [100.0, 110.0]})
    positions = pl.DataFrame({"date": dates, position_column: [1000.0, 1000.0]})
    return float(Portfolio.from_cash_position(prices, positions, aum=1e4).nav_accumulated["NAV_accumulated"][-1])


def test_one_error_does_not_break_the_process_pool() -> None:
    """The caller gets the error of the bad job and the results of the others."""
    # "fork", the default on Linux before Python 3.14, can deadlock with the threads of Polars.
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=context) as pool:
        bad, *good = [pool.submit(_final_nav, column) for column in ("Z", "A", "A")]
        with pytest.raises(AssetMismatchError, match="Z"):
            bad.result()
        assert [job.result() for job in good] == [pytest.approx(10_100.0)] * 2
