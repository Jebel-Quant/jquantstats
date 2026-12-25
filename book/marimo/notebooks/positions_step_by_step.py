# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo==0.20.4",
#     "jquantstats",
#     "polars>=2.0.0",
#     "plotly>=6.0.0",
#     "jinja2>=3.1.0",
# ]
# [tool.uv.sources]
# jquantstats = { path = "../../..", editable = true }
# ///

import marimo

__generated_with = "0.20.4"
app = marimo.App(width="medium")

with app.setup:
    from datetime import date

    import marimo as mo
    import plotly.graph_objects as go
    import polars as pl
    from polars.testing import assert_frame_equal

    from jquantstats import Portfolio

    ASSETS = ["A", "B", "C"]
    DAYS = [date(2024, 1, day) for day in range(1, 11)]
    CAPITAL = 1_000.0

    def show(frame: pl.DataFrame, digits: int = 2) -> mo.ui.table:
        """Display every row of *frame*, with rounded numbers."""
        rounded = frame.with_columns(pl.col(pl.Float64).round(digits))
        return mo.ui.table(rounded, selection=None, pagination=False, show_column_summaries=False)


@app.cell
def cell_intro() -> None:
    """Introduce the example and the rules."""
    mo.md(
        """
        # 🧮 jquantstats — From Positions to Profit, Step by Step

        You give prices for every day, but units or weights only for the days on which
        you trade. This notebook follows 3 assets over 10 days and prints every frame in
        between.

        1. Put the units on the dates of the prices.
        2. Carry them forward.
        3. Clear them on days without a price.
        4. Compute the profit, the NAV and the weights from the units.

        With weights, there is one more step at the start: on each trading day they are
        turned into units.
        """
    )
    return


# ── Prices ────────────────────────────────────────────────────────────────────


@app.cell
def cell_prices():
    """Define the prices."""
    prices = pl.DataFrame(
        {
            "date": DAYS,
            "A": [100.0, 100.0, 110.0, 110.0, 110.0, 120.0, 120.0, 120.0, 130.0, 130.0],
            "B": [None, None, 50.0, 50.0, 55.0, 55.0, 60.0, 60.0, 60.0, 66.0],
            "C": [20.0, 20.0, 20.0, 25.0, 25.0, 25.0, 20.0, None, None, None],
        }
    )
    return (prices,)


@app.cell
def cell_prices_show(prices) -> None:
    """Display the prices."""
    mo.vstack(
        [
            mo.md(
                """
                ---
                ## Prices

                **A** has a price on every day, **B** starts on day 3, and **C** is delisted after day 7.
                """
            ),
            show(prices),
        ]
    )
    return


# ── Units ─────────────────────────────────────────────────────────────────────


@app.cell
def cell_units():
    """Define the units on three days."""
    units = pl.DataFrame(
        {
            "date": [DAYS[0], DAYS[3], DAYS[7]],
            "A": [5.0, None, 2.0],
            "B": [4.0, 6.0, 0.0],
            "C": [10.0, 20.0, 20.0],
        }
    )
    return (units,)


@app.cell
def cell_units_show(units) -> None:
    """Display the units."""
    mo.vstack(
        [
            mo.md(
                """
                ---
                ## 1 · You give units

                Units are given on days 1, 4 and 8. Their dates must be dates of the prices.

                - An **empty** value means *no change*: A keeps its units on day 4.
                - A **zero** means *sell*: B is closed on day 8.
                """
            ),
            show(units),
        ]
    )
    return


@app.cell
def cell_grid(prices, units):
    """Put the units on the dates of the prices."""
    units_on_price_grid = prices.select("date").join(units, on="date", how="left", maintain_order="left")
    return (units_on_price_grid,)


@app.cell
def cell_grid_show(units_on_price_grid) -> None:
    """Display the units on the price grid."""
    mo.vstack([mo.md("### Step 1: put the units on the dates of the prices"), show(units_on_price_grid)])
    return


@app.cell
def cell_forward(units_on_price_grid):
    """Carry the units forward."""
    units_forward = units_on_price_grid.with_columns(pl.col(ASSETS).forward_fill())
    return (units_forward,)


@app.cell
def cell_forward_show(units_forward) -> None:
    """Display the units that are carried forward."""
    mo.vstack([mo.md("### Step 2: carry the units forward"), show(units_forward)])
    return


@app.cell
def cell_clear(prices, units_forward):
    """Clear the units on days without a price."""
    units_held = units_forward.with_columns(
        pl.when(prices[asset].is_not_null()).then(pl.col(asset)).alias(asset) for asset in ASSETS
    )
    return (units_held,)


@app.cell
def cell_clear_show(units_held) -> None:
    """Display the units that are held."""
    mo.vstack(
        [
            mo.md(
                """
                ### Step 3: clear the units on days without a price

                Nothing can be held without a price. B therefore starts on day 3, with the 4 units
                given on day 1, and C ends after day 7.
                """
            ),
            show(units_held),
        ]
    )
    return


@app.cell
def cell_from_position(prices, units, units_held):
    """Build the portfolio, which does the three steps itself."""
    pf_units = Portfolio.from_position(prices=prices, position=units, aum=CAPITAL)
    assert_frame_equal(pf_units.units.select(ASSETS), units_held.select(ASSETS))
    return (pf_units,)


@app.cell
def cell_from_position_show() -> None:
    """Show how the portfolio is built."""
    mo.md(
        """
        `Portfolio.from_position` does all three steps, and this notebook checks that its
        units are the same as those above:

        ```python
        pf_units = Portfolio.from_position(prices=prices, position=units, aum=1_000)
        ```
        """
    )
    return


@app.cell
def cell_units_profit(pf_units) -> None:
    """Display profit, NAV and weights for the units."""
    mo.vstack(
        [
            mo.md(
                """
                ### Step 4: profit, NAV and weights

                The profit is the units of the day before times the change in price. On day 7, for
                example, B earns 6 × 5 = 30 and C loses 20 × 5 = 100, which gives −70.
                """
            ),
            show(pf_units.nav_accumulated.select("date", "profit", "NAV_accumulated")),
            mo.md(
                """
                The weights are never carried forward. They are computed from the units on every day,
                as units × price / NAV:
                """
            ),
            show(pf_units.weights, digits=3),
        ]
    )
    return


# ── Weights ───────────────────────────────────────────────────────────────────


@app.cell
def cell_weights():
    """Define the weights on three days."""
    weights = pl.DataFrame(
        {
            "date": [DAYS[0], DAYS[3], DAYS[7]],
            "A": [0.5, None, 0.4],
            "B": [0.3, 0.3, 0.4],
            "C": [0.2, 0.2, 0.2],
        }
    )
    return (weights,)


@app.cell
def cell_weights_show(weights) -> None:
    """Display the weights."""
    mo.vstack(
        [
            mo.md(
                """
                ---
                ## 2 · You give weights

                Weights are fractions of the NAV, again on days 1, 4 and 8. As with units, empty
                means *no change* and zero means *sell*.
                """
            ),
            show(weights),
        ]
    )
    return


@app.cell
def cell_from_weights(prices, weights):
    """Build the portfolio from weights."""
    pf_weights = Portfolio.from_weights(prices=prices, weights=weights, aum=CAPITAL)
    return (pf_weights,)


@app.cell
def cell_weights_units(pf_weights) -> None:
    """Display the units computed from the weights."""
    mo.vstack(
        [
            mo.md(
                """
                ### The units

                On the days with weights, the units are NAV × weight / price. Then they are carried
                forward and cleared as before.

                - **Day 1:** B has no price, so its share stays in cash. B is not bought on day 3, but
                  only on day 4, when it gets a weight again.
                - **Day 4:** A has no weight, so it keeps its 5 units. B gets 1100 × 0.3 / 50 = 6.6 units.
                - **Day 8:** C has no price, so its weight is ignored. Its last value stays in the NAV,
                  but cannot be invested again.

                ```python
                pf_weights = Portfolio.from_weights(prices=prices, weights=weights, aum=1_000)
                ```
                """
            ),
            show(pf_weights.units, digits=3),
        ]
    )
    return


@app.cell
def cell_recompute(pf_weights, prices):
    """Recompute the weights from the units."""
    recomputed = pf_weights.units.with_columns(
        (pl.col(asset) * prices[asset] / pf_weights.nav_accumulated["NAV_accumulated"]).alias(asset) for asset in ASSETS
    )
    assert_frame_equal(pf_weights.weights.select(ASSETS), recomputed.select(ASSETS))
    return (recomputed,)


@app.cell
def cell_recompute_show(pf_weights, recomputed) -> None:
    """Display the actual weights and the NAV."""
    mo.vstack(
        [
            mo.md(
                """
                ### The actual weights

                On days 4 and 8 the assets that are traded have the weights you gave. In between
                nothing is traded, so the weights drift with the prices.
                """
            ),
            show(recomputed, digits=3),
            mo.md("### Profit and NAV"),
            show(pf_weights.nav_accumulated.select("date", "profit", "NAV_accumulated")),
        ]
    )
    return


# ── Comparison ────────────────────────────────────────────────────────────────


@app.cell
def cell_nav_chart(pf_units, pf_weights) -> None:
    """Plot the NAV of both portfolios."""
    _fig = go.Figure()
    for _label, _pf in [("from_position", pf_units), ("from_weights", pf_weights)]:
        _nav = _pf.nav_accumulated
        _fig.add_trace(
            go.Scatter(x=_nav["date"].to_list(), y=_nav["NAV_accumulated"].to_list(), mode="lines+markers", name=_label)
        )
    _fig.update_layout(title="NAV of both portfolios", xaxis_title="Date", yaxis_title="NAV", height=400)
    _fig
    return


@app.cell
def cell_summary() -> None:
    """Summarise the rules."""
    mo.md(
        """
        ---
        ## Summary

        | You give | `from_position` | `from_weights` |
        |---|---|---|
        | no row for a date | keeps the units | keeps the units |
        | an empty value | keeps the units | keeps the units |
        | zero | sells | sells |
        | a value on a day without a price | starts with the next price | is ignored |
        | a date that is not in the prices | error | error |
        | an asset that is not in the prices, or a missing one | error | error |

        A gap between two prices of an asset that you hold makes its profit undefined, and
        raises an error. Pass `max_gap=n` to carry the last price over up to *n* missing prices.
        """
    )
    return


if __name__ == "__main__":
    app.run()
