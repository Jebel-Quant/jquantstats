"""Monte Carlo simulation charts (fan chart and metric distribution)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, overload

from .._render import render
from .._specs import montecarlo_distribution_spec, montecarlo_spec
from .._specs._montecarlo import DEFAULT_SEED

if TYPE_CHECKING:
    import numpy as np
    from matplotlib.figure import Figure as MplFigure
    from plotly.graph_objects import Figure as PlotlyFigure

    from jquantstats._protocol import DataLike

    from .._backend import Backend
    from .._render import Figure


class _MonteCarloPlotsMixin:
    """Monte Carlo simulation plots for :class:`DataPlots`."""

    __slots__ = ()

    _data: DataLike

    @overload
    def montecarlo(
        self,
        n: int = ...,
        period: int = ...,
        title: str = ...,
        figsize: tuple[int, int] | None = ...,
        *,
        seed: int | np.random.Generator | None = ...,
        backend: Literal["plotly"] | None = ...,
    ) -> PlotlyFigure: ...

    @overload
    def montecarlo(
        self,
        n: int = ...,
        period: int = ...,
        title: str = ...,
        figsize: tuple[int, int] | None = ...,
        *,
        seed: int | np.random.Generator | None = ...,
        backend: Literal["matplotlib"],
    ) -> MplFigure: ...

    def montecarlo(
        self,
        n: int = 100,
        period: int = 252,
        title: str = "Monte Carlo Simulation",
        figsize: tuple[int, int] | None = None,
        *,
        seed: int | np.random.Generator | None = DEFAULT_SEED,
        backend: Backend | None = None,
    ) -> Figure:
        """Fan chart of Monte Carlo simulated cumulative return paths.

        For each asset column, draws ``n`` paths with the block bootstrap of
        ``data.stats.montecarlo`` and overlays the observed path for the
        trailing *period* observations.

        Args:
            n: Number of simulated paths per asset. Defaults to 100.
            period: Number of observations per path. Defaults to 252.
            title: Chart title. Defaults to ``"Monte Carlo Simulation"``.
            figsize: Optional figure ``(width, height)`` in pixels.
            seed: Integer seed or `numpy.random.Generator`. Defaults to a fixed
                seed, so the same data gives the same chart; ``None`` draws
                differently on every call.
            backend: Renderer to use. Defaults to the ambient selection.

        Returns:
            Figure: A fan chart.

        Raises:
            ValueError: If ``n`` or ``period`` is not a positive integer.

        """
        return render(montecarlo_spec(self._data, n, period, title, figsize, seed), backend)

    @overload
    def montecarlo_distribution(
        self,
        n: int = ...,
        period: int = ...,
        metric: str = ...,
        title: str = ...,
        figsize: tuple[int, int] | None = ...,
        *,
        seed: int | np.random.Generator | None = ...,
        backend: Literal["plotly"] | None = ...,
    ) -> PlotlyFigure: ...

    @overload
    def montecarlo_distribution(
        self,
        n: int = ...,
        period: int = ...,
        metric: str = ...,
        title: str = ...,
        figsize: tuple[int, int] | None = ...,
        *,
        seed: int | np.random.Generator | None = ...,
        backend: Literal["matplotlib"],
    ) -> MplFigure: ...

    def montecarlo_distribution(
        self,
        n: int = 1000,
        period: int = 252,
        metric: str = "sharpe",
        title: str = "Monte Carlo Distribution",
        figsize: tuple[int, int] | None = None,
        *,
        seed: int | np.random.Generator | None = DEFAULT_SEED,
        backend: Backend | None = None,
    ) -> Figure:
        """Distribution of Monte Carlo simulation metrics.

        Shows the values of ``data.stats.montecarlo_sharpe``,
        ``montecarlo_drawdown`` or ``montecarlo_cagr`` as a histogram, with the
        observed value of the trailing *period* observations overlaid as a
        vertical reference line. Undefined values are left out.

        Supported metrics:
            - ``"sharpe"`` (annualized with the frequency of the data)
            - ``"drawdown"`` (maximum drawdown, negative value)
            - ``"cagr"`` (annualized geometric return)

        Args:
            n: Number of simulations per asset. Defaults to 1000.
            period: Number of observations in each simulation. Defaults to 252.
            metric: Metric to evaluate. One of ``"sharpe"``, ``"drawdown"``,
                or ``"cagr"``.
            title: Chart title. Defaults to ``"Monte Carlo Distribution"``.
            figsize: Optional figure ``(width, height)`` in pixels.
            seed: Integer seed or `numpy.random.Generator`. Defaults to a fixed
                seed, so the same data gives the same chart; ``None`` draws
                differently on every call.
            backend: Renderer to use. Defaults to the ambient selection.

        Returns:
            Figure: A histogram figure.

        Raises:
            ValueError: If ``n`` or ``period`` is not a positive integer, or
                ``metric`` is not one of the supported names.

        """
        spec = montecarlo_distribution_spec(self._data, n, period, metric, title, figsize, seed)
        return render(spec, backend)
