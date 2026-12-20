"""Group (Brinson-Fachler) performance attribution.

Pure array arithmetic behind `Portfolio.group_attribution` and
`Portfolio.group_attribution_summary`. Nothing here knows about `Portfolio`;
the mixin hands over per-asset profits, start-of-period positions, the capital
each period's return is measured against and, optionally, benchmark weights.

Conventions
-----------
* A group's weight on row *t* is the summed cash position held over the period
  ending at *t* (i.e. the previous row's position), divided by the capital that
  row's return is measured against. That is exactly how `Portfolio.returns` is
  built, so the group contributions on a row sum to the portfolio return.
* Whatever is not invested in an asset is held in an implicit ``cash`` group
  that earns nothing. Including it makes both sets of weights sum to one, which
  is what lets allocation + selection + interaction add up to the active return
  even for a levered or partly invested book. Under-investment relative to the
  benchmark then shows up as the cash group's allocation effect.
* Where a side holds no weight in a group, that side's group return is
  undefined. The benchmark's falls back to the total benchmark return and the
  portfolio's to the benchmark group return, which sends the whole effect to
  allocation (or interaction) rather than producing ``0 / 0``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np
import polars as pl

#: Name of the implicit group holding whatever is not invested in an asset.
CASH_GROUP = "cash"

#: How single-period effects are combined over time.
Linking = Literal["auto", "arithmetic", "carino"]

# Effects measured against the benchmark; they are linked with the active
# return's Carino factors rather than the portfolio's own.
_ACTIVE_EFFECTS = ("allocation", "selection", "interaction")

# Below this the log-difference quotient of the Carino factor is replaced by its
# limit 1 / (1 + r), which it equals when the two returns coincide.
_CARINO_EPS = 1e-12


def resolve_groups(assets: Sequence[str], groups: Mapping[str, str]) -> tuple[list[str], np.ndarray]:
    """Validate the asset → group mapping and build a membership matrix.

    Args:
        assets: The portfolio's asset columns, in order.
        groups: Group label for each asset. Keys for assets the portfolio does
            not hold are ignored, so a universe-wide mapping can be reused.

    Returns:
        The group labels in order of first appearance across *assets*, and an
        ``(n_assets, n_groups)`` 0/1 matrix mapping each asset to its group.

    Raises:
        ValueError: If an asset has no group, or a group is named ``"cash"``.
    """
    missing = [asset for asset in assets if asset not in groups]
    if missing:
        raise ValueError(f"no group given for assets: {missing}")  # noqa: TRY003
    labels = list(dict.fromkeys(groups[asset] for asset in assets))
    if CASH_GROUP in labels:
        raise ValueError(f"'{CASH_GROUP}' is reserved for the uninvested remainder; rename that group")  # noqa: TRY003
    membership = np.zeros((len(assets), len(labels)))
    for i, asset in enumerate(assets):
        membership[i, labels.index(groups[asset])] = 1.0
    return labels, membership


def _with_cash(weights: np.ndarray, contributions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Append the cash group: the weight left over, contributing nothing.

    Args:
        weights: ``(t, g)`` group weights.
        contributions: ``(t, g)`` group contributions.

    Returns:
        Both arrays with one more column for cash.
    """
    cash_weight = 1.0 - weights.sum(axis=1, keepdims=True)
    return np.hstack([weights, cash_weight]), np.hstack([contributions, np.zeros_like(cash_weight)])


def _group_returns(weights: np.ndarray, contributions: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """Return each group's return, contribution / weight, with a fallback where the weight is zero.

    The last column is cash, whose return is zero by definition.

    Args:
        weights: ``(t, g)`` group weights including cash.
        contributions: ``(t, g)`` group contributions including cash.
        fallback: ``(t, g)`` values to use where a weight is zero.

    Returns:
        ``(t, g)`` group returns.
    """
    held = weights != 0.0
    returns = np.where(held, contributions / np.where(held, weights, 1.0), fallback)
    returns[:, -1] = 0.0
    return returns


def attribute(
    membership: np.ndarray,
    positions: np.ndarray,
    profits: np.ndarray,
    base: np.ndarray,
    asset_returns: np.ndarray,
    benchmark_weights: np.ndarray | None,
) -> dict[str, np.ndarray]:
    """Compute the per-period group attribution.

    Args:
        membership: ``(n_assets, n_groups)`` asset-to-group matrix.
        positions: ``(t, n_assets)`` cash positions held over each period
            (already lagged to the start of the period).
        profits: ``(t, n_assets)`` per-asset profits, net of realized costs.
        base: ``(t,)`` capital each period's return is measured against.
        asset_returns: ``(t, n_assets)`` simple asset returns.
        benchmark_weights: ``(t, n_assets)`` benchmark weights held over each
            period (already lagged), or None for contributions only.

    Returns:
        ``(t, g + 1)`` arrays keyed by column name — ``weight`` and
        ``contribution``, plus ``benchmark_weight``, ``benchmark_contribution``,
        ``allocation``, ``selection`` and ``interaction`` when a benchmark is
        given — and the ``(t,)`` totals ``portfolio_return`` and
        ``benchmark_return``. The last group column is cash.
    """
    scale = base[:, None]
    w_p, c_p = _with_cash((positions @ membership) / scale, (profits @ membership) / scale)
    total_p = c_p.sum(axis=1)
    result = {"weight": w_p, "contribution": c_p, "portfolio_return": total_p}
    if benchmark_weights is None:
        result["benchmark_return"] = np.zeros_like(total_p)
        return result

    w_b, c_b = _with_cash(benchmark_weights @ membership, (benchmark_weights * asset_returns) @ membership)
    total_b = c_b.sum(axis=1)
    r_b = _group_returns(w_b, c_b, np.broadcast_to(total_b[:, None], w_b.shape))
    r_p = _group_returns(w_p, c_p, r_b)
    active_weight = w_p - w_b
    result |= {
        "benchmark_weight": w_b,
        "benchmark_contribution": c_b,
        "allocation": active_weight * (r_b - total_b[:, None]),
        "selection": w_b * (r_p - r_b),
        "interaction": active_weight * (r_p - r_b),
        "benchmark_return": total_b,
    }
    return result


def _carino_factor(r: np.ndarray | float, r_b: np.ndarray | float) -> np.ndarray:
    """Return the Carino scaling ``(ln(1 + r) - ln(1 + r_b)) / (r - r_b)``.

    Args:
        r: Portfolio return(s).
        r_b: Benchmark return(s); zero to link a single return series.

    Returns:
        The factor, falling back to its limit ``1 / (1 + r)`` where the two
        returns coincide.
    """
    r, r_b = np.asarray(r, dtype=float), np.asarray(r_b, dtype=float)
    diff = r - r_b
    close = np.abs(diff) < _CARINO_EPS
    with np.errstate(divide="ignore", invalid="ignore"):
        quotient = (np.log1p(r) - np.log1p(r_b)) / np.where(close, 1.0, diff)
        return np.asarray(np.where(close, 1.0 / (1.0 + r), quotient))


def _link(effects: np.ndarray, r: np.ndarray, r_b: np.ndarray, linking: str) -> np.ndarray:
    """Combine ``(t, g)`` single-period effects into one total per group.

    Args:
        effects: Per-period effects.
        r: ``(t,)`` portfolio-side returns the effects explain.
        r_b: ``(t,)`` reference returns (zeros for a single series).
        linking: ``"arithmetic"`` to sum, ``"carino"`` to scale each period so
            the totals add up to the compounded difference.

    Returns:
        ``(g,)`` linked effects.
    """
    if linking == "arithmetic":
        return np.asarray(effects.sum(axis=0))
    total_r = float(np.prod(1.0 + r) - 1.0)
    total_b = float(np.prod(1.0 + r_b) - 1.0)
    k = _carino_factor(r, r_b) / _carino_factor(total_r, total_b)
    return np.asarray((effects * k[:, None]).sum(axis=0))


def summarise(per_period: dict[str, np.ndarray], linking: str) -> dict[str, np.ndarray]:
    """Collapse per-period attribution into one figure per group.

    Weights are averaged over time; contributions and effects are linked.

    Args:
        per_period: Output of `attribute`.
        linking: ``"arithmetic"`` or ``"carino"``.

    Returns:
        ``(g + 1,)`` arrays keyed by the same column names as *per_period*
        (without the total-return entries).
    """
    r_p, r_b = per_period["portfolio_return"], per_period["benchmark_return"]
    zero = np.zeros_like(r_p)
    out: dict[str, np.ndarray] = {}
    for name, values in per_period.items():
        if values.ndim == 1:
            continue
        if name.endswith("weight"):
            out[name] = values.mean(axis=0)
        elif name in _ACTIVE_EFFECTS:
            out[name] = _link(values, r_p, r_b, linking)
        elif name == "benchmark_contribution":
            out[name] = _link(values, r_b, zero, linking)
        else:
            out[name] = _link(values, r_p, zero, linking)
    return out


def to_frame(labels: Sequence[str], columns: dict[str, np.ndarray], index: pl.DataFrame | None) -> pl.DataFrame:
    """Lay attribution arrays out as a long frame, one row per (period, group).

    Args:
        labels: Group labels, excluding cash.
        columns: ``(t, g + 1)`` or ``(g + 1,)`` arrays keyed by column name.
            Only 2-D arrays are used when *index* is given, 1-D otherwise.
        index: The per-period index columns (e.g. ``date``) to repeat for every
            group, or None for a one-row-per-group summary.

    Returns:
        The long frame: the index columns, ``group``, then the value columns.
    """
    groups = [*labels, CASH_GROUP]
    if index is None:
        data = {name: values for name, values in columns.items() if values.ndim == 1}
        return pl.DataFrame({"group": groups, **data})
    data = {name: values.ravel() for name, values in columns.items() if values.ndim == 2}
    n_rows = next(iter(data.values())).size // len(groups)
    frame = pl.DataFrame({"group": groups * n_rows, **data})
    if index.width:
        repeated = index.select(pl.all().gather(pl.int_range(frame.height) // len(groups)))
        frame = repeated.hstack(frame)
    return frame
