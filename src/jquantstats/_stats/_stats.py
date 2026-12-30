"""Statistical analysis tools for financial returns data.

This module provides the `Stats` dataclass, which is the public-facing
class that combines five mixin classes:

- `BasicStatsMixin` — basic statistics,
  volatility, win/loss metrics, and risk metrics (VaR, Sharpe inputs, Kelly).
- `RiskStatsMixin` — the risk-adjusted ratio family: Sharpe, Sortino, Omega and
  their probabilistic / smart / adjusted variants.
- `ConcentrationStatsMixin` — Herfindahl-Hirschman concentration of gains and
  losses (`hhi_positive`, `hhi_negative`).
- `BenchmarkStatsMixin` — benchmark-relative and factor analytics (R², alpha,
  beta, information ratio, Treynor).
- `FactorStatsMixin` — multi-factor OLS regression (alpha, betas, t-stats).
- `DrawdownMixin` — cumulative returns, drawdown series, max drawdown, and
  per-episode drawdown details.
- `ReportingStatsMixin` — temporal reporting: CAGR, expected return, RAR,
  Calmar, recovery factor, drawdown duration, monthly win rate.
- `CaptureStatsMixin` — up- and down-market capture ratios.
- `SummaryStatsMixin` — the tidy `summary` table and its `annual_breakdown`.
- `PeriodicReportingMixin` — period-bucketed tables: monthly-returns pivot,
  distribution across calendar frequencies, benchmark comparison, worst-N periods.
- `RollingStatsMixin` — rolling-window
  time-series metrics (rolling Sharpe, Sortino, and volatility).
- `MonteCarloStatsMixin` — block-bootstrap Monte Carlo simulation distributions
  for total return, Sharpe, max drawdown, and CAGR.

Module-level helpers and the ``columnwise_stat`` / ``to_frame`` decorators are
defined in `jquantstats._stats._core` and re-exported here for backwards
compatibility.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from ._basic import BasicStatsMixin
from ._benchmark import BenchmarkStatsMixin
from ._capture import CaptureStatsMixin
from ._concentration import ConcentrationStatsMixin
from ._core import (
    columnwise_stat,
    drawdown_series,
    series_mean,
    to_float,
    to_frame,
)
from ._drawdown import DrawdownMixin
from ._factor import FactorStatsMixin
from ._internals import (
    annualization_factor,
    compounded_return,
    downside_risk,
    nav_series,
)
from ._montecarlo import MonteCarloStatsMixin
from ._performance import RiskStatsMixin
from ._periodic import PeriodicReportingMixin
from ._reporting import ReportingStatsMixin
from ._rolling import RollingStatsMixin
from ._summary import SummaryStatsMixin

if TYPE_CHECKING:
    from ..data import Data

__all__ = [
    "Stats",
    "annualization_factor",
    "columnwise_stat",
    "compounded_return",
    "downside_risk",
    "drawdown_series",
    "nav_series",
    "series_mean",
    "to_float",
    "to_frame",
]


class Stats(
    BasicStatsMixin,
    RiskStatsMixin,
    ConcentrationStatsMixin,
    BenchmarkStatsMixin,
    FactorStatsMixin,
    DrawdownMixin,
    ReportingStatsMixin,
    CaptureStatsMixin,
    SummaryStatsMixin,
    PeriodicReportingMixin,
    RollingStatsMixin,
    MonteCarloStatsMixin,
):
    """Statistical analysis tools for financial returns data.

    Provides a comprehensive set of methods for calculating various financial
    metrics and statistics on returns data, including:

    - Basic statistics (mean, skew, kurtosis)
    - Risk metrics (volatility, value-at-risk, drawdown)
    - Performance ratios (Sharpe, Sortino, information ratio)
    - Win/loss metrics (win rate, profit factor, payoff ratio)
    - Rolling calculations (rolling volatility, rolling Sharpe)
    - Factor analysis (alpha, beta, R-squared)
    - Concentration metrics (``hhi_positive``, ``hhi_negative``) — optional
      Herfindahl-Hirschman Index diagnostics that quantify how concentrated
      gains and losses are across time periods.  These are public API but are
      not included in ``summary()`` by default.

    Parameters that make no sense raise a ``ValueError``: periods per year that
    are not positive, quantile levels outside 0 to 1, and counts below 1.

    Metrics are organised into focused modules:

    - `BasicStatsMixin`
    - `RiskStatsMixin`
    - `ConcentrationStatsMixin`
    - `BenchmarkStatsMixin`
    - `FactorStatsMixin`
    - `DrawdownMixin`
    - `ReportingStatsMixin`
    - `CaptureStatsMixin`
    - `SummaryStatsMixin`
    - `PeriodicReportingMixin`
    - `RollingStatsMixin`
    - `MonteCarloStatsMixin`

    Attributes:
        all: A DataFrame combining all data (index, returns, benchmark) for
            easy column selection.
    """

    def __init__(self, data: Data) -> None:
        self._data = data
        self.all: pl.DataFrame = data.all

    def __repr__(self) -> str:
        """Return a string representation of the Stats object."""
        return f"Stats(assets={self._data.assets})"

    @property
    def assets(self) -> list[str]:
        """Asset column names (excludes benchmark and date)."""
        return self._data.assets

    @property
    def returns(self) -> pl.DataFrame:
        """Returns DataFrame (asset columns only, no benchmark)."""
        return self._data.returns

    @property
    def benchmark(self) -> pl.DataFrame | None:
        """Benchmark DataFrame, or None when no benchmark was provided."""
        return self._data.benchmark

    @property
    def date_col(self) -> list[str]:
        """Date column name(s) present in the index, or empty list."""
        return self._data.date_col

    @property
    def index(self) -> pl.DataFrame:
        """Index DataFrame (date or integer range)."""
        return self._data.index
