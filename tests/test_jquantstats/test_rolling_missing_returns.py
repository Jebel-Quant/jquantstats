"""Rolling metrics are computed from the returns that exist in each window (#1236)."""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from jquantstats import Data

ROWS = 60
WINDOW = 10
DATES = [date(2024, 1, 1) + timedelta(days=i) for i in range(ROWS)]  # starts on a Monday, ends on a Thursday


def _returns(seed: int) -> list[float | None]:
    """Return random returns, without any on weekends. With seed 3 every window has a loss."""
    values = np.random.default_rng(seed).normal(0.001, 0.01, ROWS)
    return [None if day.weekday() >= 5 else float(value) for day, value in zip(DATES, values, strict=True)]


def _data(asset: list[float | None], bench: list[float | None] | None = None) -> Data:
    """Build a Data object with one asset and, if given, a benchmark."""
    benchmark = None if bench is None else pl.DataFrame({"date": DATES, "M": bench})
    return Data.from_returns(returns=pl.DataFrame({"date": DATES, "A": asset}), benchmark=benchmark)


def _expected(metric: Callable[[np.ndarray], float], *columns: list[float | None]) -> list[float | None]:
    """Compute *metric* window by window from the rows on which all *columns* have a value."""
    result: list[float | None] = [None] * (WINDOW - 1)
    for end in range(WINDOW, ROWS + 1):
        rows = zip(*(column[end - WINDOW : end] for column in columns), strict=True)
        result.append(metric(np.array([row for row in rows if None not in row])))
    return result


def _drawn(expected: list[float | None]) -> list[float]:
    """Return the values as a chart holds them, with NaN for an empty point."""
    return [math.nan if value is None else value for value in expected]


def _sharpe(rows: np.ndarray) -> float:
    """Return the Sharpe ratio per year of 252 periods."""
    return float(rows.mean() / rows.std(ddof=1) * math.sqrt(252))


def _sortino(rows: np.ndarray) -> float:
    """Return the Sortino ratio per year of 252 periods."""
    return float(rows.mean() / math.sqrt((np.minimum(rows, 0.0) ** 2).mean()) * math.sqrt(252))


def _volatility(rows: np.ndarray) -> float:
    """Return the volatility per year of 252 periods."""
    return float(rows.std(ddof=1) * math.sqrt(252))


def _beta(rows: np.ndarray) -> float:
    """Return the beta of the first column against the second."""
    return float(np.cov(rows.T)[0, 1] / rows[:, 1].var(ddof=1))


def _alpha(rows: np.ndarray) -> float:
    """Return the alpha of the first column against the second, for 252 periods."""
    return float((rows[:, 0].mean() - _beta(rows) * rows[:, 1].mean()) * 252)


METRICS = {"rolling_sharpe": _sharpe, "rolling_sortino": _sortino, "rolling_volatility": _volatility}


@pytest.mark.parametrize("name", METRICS)
def test_rolling_metrics_skip_missing_returns(name: str) -> None:
    """Statistic and chart have a value on every row from the first full window."""
    asset = _returns(3)
    data = _data(asset)
    expected = _expected(METRICS[name], asset)
    kwargs = {"rolling_period": WINDOW, "periods_per_year": 252}
    assert getattr(data.stats, name)(**kwargs)["A"].to_list() == pytest.approx(expected)
    assert list(getattr(data.plots, name)(**kwargs).data[0].y) == pytest.approx(_drawn(expected), nan_ok=True)


def test_beta_uses_common_days() -> None:
    """Alpha and beta only use rows on which both the asset and the benchmark have a return."""
    asset, bench = _returns(3), _returns(2)
    asset[22] = None
    bench[30] = None
    data = _data(asset, bench)
    greeks = data.stats.rolling_greeks(rolling_period=WINDOW, periods_per_year=252)
    beta = _expected(_beta, asset, bench)
    assert greeks["A_beta"].to_list() == pytest.approx(beta)
    assert greeks["A_alpha"].to_list() == pytest.approx(_expected(_alpha, asset, bench))
    chart = data.plots.rolling_beta(rolling_period=WINDOW, rolling_period2=None)
    assert list(chart.data[0].y) == pytest.approx(_drawn(beta), nan_ok=True)


def test_implied_volatility_skips_missing_returns() -> None:
    """The window of the log-return volatility skips missing returns."""
    asset = _returns(3)
    expected = _expected(lambda rows: float(np.log1p(rows).std(ddof=1) * math.sqrt(WINDOW)), asset)
    assert _data(asset).stats.implied_volatility(periods=WINDOW)["A"].to_list() == pytest.approx(expected)


def test_pct_rank_leaves_out_missing_prices() -> None:
    """The rank compares the prices that exist, and is empty where the price is missing."""
    asset = _returns(3)
    prices = (pl.Series(asset) + 1.0).cum_prod().to_list()
    ranks = _expected(lambda rows: float((rows <= rows[-1]).mean() * 100.0), prices)
    expected = [None if price is None else rank for price, rank in zip(prices, ranks, strict=True)]
    assert _data(asset).stats.pct_rank(window=WINDOW)["A"].to_list() == pytest.approx(expected)


def test_volatility_adjusted_returns_skip_missing_returns() -> None:
    """Each return is divided by the volatility of the window that ends one row earlier."""
    asset = _returns(3)
    volatility = [None, *_expected(lambda rows: float(rows.std(ddof=1)), asset)[:-1]]
    expected = [None if r is None or v is None else r / v for r, v in zip(asset, volatility, strict=True)]
    result = _data(asset).utils.to_volatility_adjusted_returns(window=WINDOW)["A"].to_list()
    assert result == pytest.approx(expected)


def test_winsorise_clips_despite_missing_returns() -> None:
    """An extreme return is clipped to the bound of the window that ends one row earlier."""
    asset = _returns(3)
    asset[30] = 0.5
    window = np.array([r for r in asset[30 - WINDOW : 30] if r is not None])
    result = _data(asset).utils.winsorise(window=WINDOW)["A"].to_list()
    assert result[30] == pytest.approx(window.mean() + 3.0 * window.std(ddof=1))
    assert [r is None for r in result] == [r is None for r in asset]


def test_windows_stay_between_first_and_last_return() -> None:
    """An asset that starts late or ends early has no value from a window that is not full."""
    asset = [None] * 14 + _returns(3)[14:47] + [None] * (ROWS - 47)
    data = _data(asset, _returns(2))
    # The first return is on row 14 and the last one on row 46, both weekdays.
    expected = [row for row in range(ROWS) if 14 + WINDOW - 1 <= row <= 46]
    greeks = data.stats.rolling_greeks(rolling_period=WINDOW)["A_beta"]
    for values in (data.stats.rolling_sharpe(rolling_period=WINDOW)["A"], greeks):
        assert [row for row, value in enumerate(values) if value is not None] == expected


def test_long_gap_is_empty() -> None:
    """A window without any return has no value, and one with a single return no volatility."""
    asset = _returns(3)
    asset[15:40] = [None] * 25
    volatility = _data(asset).stats.rolling_volatility(rolling_period=WINDOW)["A"]
    # Rows 40 and 41 are a weekend, so row 42 has the first return after the gap.
    assert volatility[24:43].is_null().all()
    assert volatility[43:].is_not_null().all()
