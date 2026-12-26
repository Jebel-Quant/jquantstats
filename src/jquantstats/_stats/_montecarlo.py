"""Monte Carlo simulation statistics."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from .._compounding import check_compoundable
from .._periods import returns_per_year
from ..exceptions import NonPositivePeriodsPerYearError, NonPositiveWindowError

if TYPE_CHECKING:
    from ..data import Data


class _MonteCarloStatsMixin:
    """Mixin providing Monte Carlo simulation statistics for return series."""

    _data: Data
    all: pl.DataFrame

    if TYPE_CHECKING:
        from .._protocol import DataLike

        data: DataLike

    @staticmethod
    def _validate_positive_integer(name: str, value: int) -> int:
        """Validate that *value* is a positive integer."""
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise NonPositiveWindowError(name)
        return value

    @staticmethod
    def _block_bootstrap_paths(
        values: np.ndarray, n: int, period: int, block_size: int, rng: np.random.Generator
    ) -> np.ndarray:
        """Generate *n* return paths via circular block bootstrap, returning an ``(n, period)`` array.

        Block starts are drawn uniformly over all observations and a block that
        runs past the last observation wraps around to the first (Politis and
        Romano, 1992). Every observation is therefore drawn with equal
        probability. A non-circular moving-block bootstrap would draw the first
        and last observations at ``1 / block_size`` of the rate of interior
        ones, biasing any statistic of a series whose behaviour changes through
        the sample.

        All *n* paths are sampled simultaneously using fully vectorised numpy
        indexing — no Python-level loop is required.

        Args:
            values: 1-D array of historical returns.
            n: Number of simulation paths.
            period: Length of each simulated path (number of return observations).
            block_size: Block length for the block bootstrap resampling.
            rng: Source of the random block starts.

        Returns:
            np.ndarray: Float64 array of shape ``(n, period)``.

        """
        n_obs = values.size
        if n_obs == 0:  # pragma: no cover
            return np.full((n, period), np.nan, dtype=np.float64)

        n_blocks = math.ceil(period / block_size)
        # Draw all block starting indices at once: shape (n, n_blocks)
        starts = rng.integers(0, n_obs, size=(n, n_blocks))
        # Build full index array: (n, n_blocks, block_size), wrapping past the end
        idx = (starts[:, :, np.newaxis] + np.arange(block_size)[np.newaxis, np.newaxis, :]) % n_obs
        # Flatten and trim to the requested period length
        return np.asarray(values[idx].reshape(n, -1)[:, :period])

    def _returns_per_year(self, periods_per_year: int | float | None) -> dict[str, float]:
        """Return the annualisation factor of each asset.

        Args:
            periods_per_year: The factor given by the caller, or None to infer
                it from the returns of each asset.

        Returns:
            dict[str, float]: Asset name → number of returns per year.

        Raises:
            NonPositivePeriodsPerYearError: If *periods_per_year* is not positive and finite.

        """
        if periods_per_year is None:
            rows = self._data._periods_per_year
            return {col: returns_per_year(rows, series) for col, series in self._data.items()}
        if not (periods_per_year > 0 and math.isfinite(periods_per_year)):
            raise NonPositivePeriodsPerYearError
        return dict.fromkeys(self._data.assets, float(periods_per_year))

    def _simulate_distribution(
        self, n: int, period: int, seed: int | np.random.Generator | None = None
    ) -> dict[str, np.ndarray]:
        """Prepare validated inputs and sample *n* block-bootstrap paths per asset.

        Returns a dict mapping each asset column name to an ``(n, period)``
        float64 array of simulated return paths.  Assets with no usable data
        map to an ``(n, period)`` array of NaN.

        Args:
            n: Number of simulation paths (must be a positive integer).
            period: Path length in return observations (must be a positive integer).
            seed: Seed or generator for the random draws; ``None`` draws
                differently on every call.

        Returns:
            dict[str, np.ndarray]: Asset name → ``(n, period)`` paths array.

        """
        n = self._validate_positive_integer("n", n)
        period = self._validate_positive_integer("period", period)
        block_size = max(1, round(period**0.5))

        rng = np.random.default_rng(seed)
        paths: dict[str, np.ndarray] = {}
        for col, series in self._data.items():
            clean = series.cast(pl.Float64).drop_nulls().drop_nans()
            values = np.asarray(clean.to_numpy(), dtype=np.float64)
            if values.size == 0:
                paths[col] = np.full((n, period), np.nan, dtype=np.float64)
            else:
                block = min(block_size, values.size)
                paths[col] = self._block_bootstrap_paths(values, n, period, block, rng)
        return paths

    def montecarlo(
        self, n: int = 1000, period: int = 252, *, seed: int | np.random.Generator | None = None
    ) -> pl.DataFrame:
        """Simulate cumulative returns across *n* block-bootstrap paths.

        Args:
            n: Number of Monte Carlo paths. Defaults to 1000.
            period: Simulation horizon in return observations. Defaults to 252.
            seed: Integer seed or `numpy.random.Generator`. The same integer
                gives the same simulation; ``None`` (default) draws
                differently on every call.

        Returns:
            pl.DataFrame: Shape ``(n, n_assets)`` — one simulated terminal
            cumulative return per path and asset.


        Returns NaN when:
            Entries are NaN for assets with no usable (non-null, non-NaN)
            observations.
        """
        check_compoundable(self._data.all, self._data.assets)
        paths = self._simulate_distribution(n=n, period=period, seed=seed)
        result = {col: np.prod(1.0 + arr, axis=1) - 1.0 for col, arr in paths.items()}
        return pl.DataFrame(result)

    def montecarlo_sharpe(
        self,
        n: int = 1000,
        period: int = 252,
        periods_per_year: int | float | None = None,
        *,
        seed: int | np.random.Generator | None = None,
    ) -> pl.DataFrame:
        """Simulate the Sharpe-ratio distribution across block-bootstrap paths.

        Args:
            n: Number of Monte Carlo paths. Defaults to 1000.
            period: Simulation horizon in return observations. Defaults to 252.
            periods_per_year: Annualisation factor. Defaults to the value
                inferred from the data.
            seed: Integer seed or `numpy.random.Generator`. The same integer
                gives the same simulation; ``None`` (default) draws
                differently on every call.

        Returns:
            pl.DataFrame: Shape ``(n, n_assets)`` — one simulated annualised
            Sharpe ratio per path and asset.


        Returns NaN when:
            Entries are NaN when a path's standard deviation is zero or the asset
            has no usable observations.
        """
        annual = self._returns_per_year(periods_per_year)
        paths = self._simulate_distribution(n=n, period=period, seed=seed)
        result: dict[str, np.ndarray] = {}
        for col, arr in paths.items():
            means = arr.mean(axis=1)
            stds = arr.std(axis=1, ddof=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                result[col] = np.where(stds == 0.0, np.nan, means / stds * math.sqrt(annual[col]))
        return pl.DataFrame(result)

    def montecarlo_drawdown(
        self, n: int = 1000, period: int = 252, *, seed: int | np.random.Generator | None = None
    ) -> pl.DataFrame:
        """Simulate the maximum-drawdown distribution across block-bootstrap paths.

        Args:
            n: Number of Monte Carlo paths. Defaults to 1000.
            period: Simulation horizon in return observations. Defaults to 252.
            seed: Integer seed or `numpy.random.Generator`. The same integer
                gives the same simulation; ``None`` (default) draws
                differently on every call.

        Returns:
            pl.DataFrame: Shape ``(n, n_assets)`` — one simulated maximum
            drawdown per path and asset (values in ``[-1, 0]``).


        Returns NaN when:
            Entries are NaN for assets with no usable (non-null, non-NaN)
            observations.
        """
        check_compoundable(self._data.all, self._data.assets)
        paths = self._simulate_distribution(n=n, period=period, seed=seed)
        result: dict[str, np.ndarray] = {}
        for col, arr in paths.items():
            nav = np.cumprod(1.0 + arr, axis=1)
            # The peak starts at the initial capital, so a first-day loss counts.
            hwm = np.maximum(np.maximum.accumulate(nav, axis=1), 1.0)
            result[col] = np.min(nav / hwm - 1.0, axis=1)
        return pl.DataFrame(result)

    def montecarlo_cagr(
        self,
        n: int = 1000,
        period: int = 252,
        periods_per_year: int | float | None = None,
        *,
        seed: int | np.random.Generator | None = None,
    ) -> pl.DataFrame:
        """Simulate the CAGR distribution across block-bootstrap paths.

        Args:
            n: Number of Monte Carlo paths. Defaults to 1000.
            period: Simulation horizon in return observations. Defaults to 252.
            periods_per_year: Annualisation factor. Defaults to the value
                inferred from the data.
            seed: Integer seed or `numpy.random.Generator`. The same integer
                gives the same simulation; ``None`` (default) draws
                differently on every call.

        Returns:
            pl.DataFrame: Shape ``(n, n_assets)`` — one simulated annualised
            CAGR per path and asset.


        Returns NaN when:
            Entries are NaN when a path's terminal compound return is non-positive
            or the asset has no usable observations.
        """
        annual = self._returns_per_year(periods_per_year)
        check_compoundable(self._data.all, self._data.assets)
        paths = self._simulate_distribution(n=n, period=period, seed=seed)
        result: dict[str, np.ndarray] = {}
        for col, arr in paths.items():
            totals = np.prod(1.0 + arr, axis=1)
            with np.errstate(invalid="ignore"):
                result[col] = np.where(totals > 0, totals ** (annual[col] / period) - 1.0, np.nan)
        return pl.DataFrame(result)
