---
icon: material/rocket-launch
---

# Getting Started

jQuantStats provides two entry points depending on what data you have:

| You have… | Use… | Why |
|-----------|------|-----|
| Prices **and** positions | [`Portfolio`](#route-a-portfolio) | Unlocks execution-delay analysis, turnover analytics, and cost modelling |
| Returns (or prices only) | [`Data`](#route-b-data) | Lighter-weight path; easiest migration from QuantStats |

```mermaid
flowchart TD
    Q1{What data do you have?}
    Q1 -- "prices + positions" --> PF["Portfolio.from_cash_position(...)"]
    Q1 -- "returns only" --> DR["Data.from_returns(...)"]
    Q1 -- "prices only" --> DP["Data.from_prices(...)"]
    PF --> PA["stats · plots · report<br/>+ turnover · costs · lag() · attribution"]
    DR --> DA["stats · plots · report"]
    DP --> DA
```

Both routes expose the same stats, plots, and report API.

---

## First five minutes

A complete, runnable example — returns in, Sharpe out:

```python
import polars as pl
from jquantstats import Data

returns = pl.DataFrame(
    {
        "Date": ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"],
        "Fund": [0.011, -0.004, 0.007, 0.002],
    }
).with_columns(pl.col("Date").str.to_date())

data = Data.from_returns(returns)
print(data.stats.sharpe())  # {'Fund': ...} — annualised
data.plots.snapshot().show()  # interactive Plotly chart
```

Swap the inline frame for your own returns (pandas works too — any
narwhals-compatible frame is accepted) and you have a full tear sheet via
`data.reports.full()`. The rest of this page covers the two entry points in
depth; runnable notebooks live under [Examples](examples.md).

---

## Installation

```bash
pip install jquantstats
```

!!! info "Python version"
    Python **3.12+** is required.

Optional extras:

```bash
pip install jquantstats[mpl]    # matplotlib rendering backend
pip install jquantstats[plot]   # static chart export via kaleido
pip install jquantstats[web]    # FastAPI web server
```

---

## Route A: Portfolio

Use `Portfolio` when you have **prices** and **positions**. This unlocks
position-level analytics — turnover, cost modelling, execution-delay analysis —
that are impossible from returns alone.

Internally, `Portfolio` derives everything from the three raw inputs:

```mermaid
flowchart LR
    P[prices] --> PR["profits<br/>(per-asset daily P&amp;L)"]
    CP[positions] --> PR
    PR --> PT["profit<br/>(aggregate daily P&amp;L)"]
    PT --> NAV["nav_accumulated /<br/>nav_compounded"]
    AUM[aum] --> NAV
    PT --> RET["returns<br/>(profit / AUM)"]
    AUM --> RET
    RET --> OUT["stats · plots · report"]
    CP --> TO[turnover] --> COST["cost_adjusted_returns ·<br/>trading_cost_impact"]
    COST --> AD["as_data(frame)"] --> OUT
```

`stats`, `plots` and `report` read the gross `returns` series. To run the same
metrics over a *derived* one — cost-adjusted, fee-deducted, or hand-built — pass
the frame through `pf.as_data(frame)`:

```python
net = pf.deduct_management_fee(annual_fee=0.0085, base=pf.cost_adjusted_returns(cost_bps=5))
pf.as_data(net).stats.sharpe()
```

Prefer it to building the `Data` yourself: `pf.returns` and the cost frames also
carry `profit` and `NAV_accumulated` columns, and `Data.from_returns` would score
those as two additional assets. `as_data` keeps only `returns`.

### Build a Portfolio

=== "Cash positions"

    ```python
    from datetime import date
    import polars as pl
    from jquantstats import Portfolio

    prices = pl.DataFrame(
        {
            "date": [date(2020, 1, 2), date(2020, 1, 3), date(2020, 1, 6)],
            "AAPL": [75.09, 74.36, 75.80],
            "MSFT": [160.62, 158.96, 159.03],
        }
    )

    # Dollar amount held per asset each day
    positions = pl.DataFrame(
        {
            "date": [date(2020, 1, 2), date(2020, 1, 3), date(2020, 1, 6)],
            "AAPL": [500_000.0, 500_000.0, 600_000.0],
            "MSFT": [300_000.0, 300_000.0, 300_000.0],
        }
    )

    pf = Portfolio.from_cash_position(
        prices=prices,
        cash_position=positions,
        aum=1_000_000,
    )
    ```

=== "Share counts"

    ```python
    # If you track shares rather than dollar amounts
    pf = Portfolio.from_position(
        prices=prices,
        position=shares_df,  # units held per asset
        aum=1_000_000,
    )
    ```

=== "Risk-scaled positions"

    ```python
    # Positions expressed as a fraction of volatility budget
    pf = Portfolio.from_risk_position(
        prices=prices,
        risk_position=risk_df,
        aum=1_000_000,
        vola=32,  # EWMA lookback in periods (int, or dict[str, int] per asset)
    )
    ```

=== "Sparse target weights"

    ```python
    # Target weights on rebalancing dates (others null or left out). Units are held
    # in between, so weights drift with prices; each rebalancing is sized off
    # the NAV reached and pays cost_bps on its traded notional.
    pf = Portfolio.from_weights(
        prices=prices,
        weights=weights_df,  # fraction of NAV per asset, null = no rebalance
        aum=1_000_000,
        cost_bps=5.0,
        compounding=True,  # False: size off the constant aum instead
    )
    pf.realized_costs  # per-asset costs paid, already inside NAV and returns
    ```

The first three measure each return against the constant `aum` by default. Pass
`compounding=True` to measure it against the NAV of the previous period, as
`from_weights` does.

### Core series

Each is a table with a `date` column. The series it is named after comes with the
columns it is computed from:

```python
pf.returns  # pl.DataFrame: date | profit | NAV_accumulated | returns
pf.nav_compounded  # pl.DataFrame: date | profit | NAV_accumulated | returns | NAV_compounded
pf.drawdown  # pl.DataFrame: date | ... | highwater | drawdown | drawdown_pct
```

Select the column to get a `pl.Series`, for example `pf.returns["returns"]`.

### Stats

```python
pf.stats.sharpe()  # {'returns': 1.34}
pf.stats.max_drawdown()
pf.stats.volatility()
pf.stats.summary()  # pl.DataFrame: metric | returns
```

The metrics describe the portfolio as a whole, so each `dict` has the single key
`returns`. With `Data` (Route B) there is one key per return column,
including the benchmark.

### Plots

```python
fig = pf.plots.snapshot()  # NAV + drawdown dashboard
fig = pf.plots.rolling_sharpe_plot(window=60)
fig.show()  # opens in browser / notebook
```

### Report

```python
pf.report.to_html(path="output/report.html")  # parent dirs are created for you
```

---

## Route B: Data

Use `Data` when you already have a **return series** (or just prices without
positions). This is the lighter-weight path and accepts pandas DataFrames too.

=== "From returns"

    ```python
    from datetime import date
    import polars as pl
    from jquantstats import Data

    returns = pl.DataFrame(
        {
            "Date": [date(2020, 1, 2), date(2020, 1, 3), date(2020, 1, 6)],
            "Strategy": [0.012, -0.009, 0.005],
        }
    )
    benchmark = pl.DataFrame(
        {
            "Date": [date(2020, 1, 2), date(2020, 1, 3), date(2020, 1, 6)],
            "Benchmark": [0.004, -0.003, 0.002],
        }
    )

    data = Data.from_returns(
        returns=returns,
        benchmark=benchmark,  # optional, a frame of its own
        rf=0.0,  # risk-free rate (float or time-varying DataFrame)
    )
    ```

=== "From prices"

    ```python
    data = Data.from_prices(
        prices=prices_df,  # pl.DataFrame: date + asset columns
    )
    ```

=== "From pandas"

    ```python
    import pandas as pd
    import polars as pl

    # Convert pd.Series with DatetimeIndex to pl.DataFrame
    returns_pl = pl.from_pandas(returns_pd.rename("Strategy").reset_index())
    data = Data.from_returns(returns=returns_pl)
    ```

### The date column

The date column is identified by **type, not by name**: the first temporal
column of each input frame is used, whether it is called `Date`, `timestamp`,
or anything else. Returns, benchmark and risk-free frames are resolved
independently, so they need not agree on a label.

Whatever it was called on the way in, the object exposes it as `date` — the
same name the `Portfolio` internals use, so one reader works against both
routes:

```python
data.index["date"]  # the date series
data.date_col  # ['date'] — the supported way to read the name
pf.data.date_col  # ['date'] — a Portfolio's Data agrees
```

Pass `date_col="…"` to nominate a column explicitly. That is required for a
date-free (integer-indexed) frame, since there is no temporal column to find;
such an index keeps its own name rather than being relabelled `date`.

### Stats

```python
data.stats.sharpe()  # {'Strategy': 1.34, 'Benchmark': 0.91}
data.stats.sortino()
data.stats.cagr()
data.stats.annual_breakdown()  # pl.DataFrame: year | metric | Strategy | Benchmark
```

### Plots

```python
fig = data.plots.snapshot()
fig = data.plots.monthly_heatmap()
fig = data.plots.histogram()
fig.show()
```

### Report

```python
html = data.reports.full()
```

---

## Choosing a plotting backend

Charts render with Plotly by default. Install the `mpl` extra and you can ask
for matplotlib instead, which is markedly cheaper when a script builds many
charts at once — the reason the option exists.

```bash
pip install jquantstats[mpl]
```

Three ways to select it, most specific first:

```python
import jquantstats as jqs

# 1. one call
fig = data.plots.drawdown(backend="matplotlib")

# 2. a block — restored on exit, even if the body raises
with jqs.plot_backend("matplotlib"):
    fig = data.plots.drawdown()

# 3. the process-wide default
jqs.set_plot_backend("matplotlib")
fig = data.plots.drawdown()
fig.savefig("drawdown.png")
jqs.set_plot_backend("plotly")  # back to the default
```

Save matplotlib charts with `fig.savefig(...)`. They are not registered with
pyplot, so `fig.show()` raises an `AttributeError`; it works for Plotly charts only.

Both backends draw from the same numbers, so the two figures plot identical
series. What differs is what a figure *is*: `plotly.graph_objects.Figure` one
way, `matplotlib.figure.Figure` the other.

!!! note "The matplotlib backend is static"

    Hover tooltips, the date range-selector buttons and legend click-to-toggle
    are interactive features with no matplotlib equivalent, so they are simply
    absent. Everything that determines *what* is plotted — series, colours,
    axis scales and tick formats — is reproduced.

HTML reports (`portfolio.report.to_html()`, `data.reports.full()`) always
render Plotly regardless of the selected backend, since they embed Plotly JSON
and link plotly.js.

---

## Execution-Delay Analysis

!!! tip "Portfolio route only"
    Execution-delay analysis requires the `Portfolio` entry point.
    A return series does not carry enough information to reconstruct
    what happens under different execution assumptions.

Simulate what happens if signals are executed one or more days late:

```python
pf_t0 = pf  # ideal T+0
pf_t1 = pf.lag(1)  # T+1 fill — signal today, fills tomorrow
pf_t2 = pf.lag(2)  # T+2 fill

print(pf_t0.stats.sharpe())  # {'returns': 1.34}
print(pf_t1.stats.sharpe())  # {'returns': 1.28}
print(pf_t2.stats.sharpe())  # {'returns': 1.19}

# Visualise the full lead/lag sweep as a single chart
fig = pf.plots.lead_lag_ir_plot(start=-5, end=10)
fig.show()
```

`pf.lag(n)` returns a new `Portfolio` that holds the same units `n` periods later,
valued at the prices of the later days.
All downstream accessors — `.stats`, `.plots`, `.report` — recompute on the
shifted positions, so a single call gives you the full analytics picture
under a different execution assumption.

---

## Transaction Costs

!!! tip "Portfolio route only"
    Cost modelling requires the `Portfolio` entry point.

See [Cost Models](cost_models.md) for the full reference. Quick example:

```python
from jquantstats import CostModel, Portfolio

pf = Portfolio.from_cash_position(
    prices=prices,
    cash_position=positions,
    aum=1_000_000,
    cost_model=CostModel.turnover_bps(5.0),  # 5 bps one-way cost on AUM turnover
)

# Sweep Sharpe ratio across 0 → 20 bps — how robust is the strategy?
impact = pf.trading_cost_impact(max_bps=20)
print(impact)
```

---

## NaN / null handling

!!! warning "Missing values are accepted by default"
    A missing value, `null` or `NaN`, is kept as `null`, and the statistics skip
    it. They are then based on fewer returns, without a warning.

Use the `null_strategy` parameter to reject, remove or fill missing values:

```python
# Mirrors pandas / QuantStats — silently drop rows with nulls
data = Data.from_returns(returns=returns, null_strategy="drop")

# Forward-fill nulls before computing statistics
data = Data.from_returns(returns=returns, null_strategy="forward_fill")

# Raise an error if any null is found (useful during development)
data = Data.from_returns(returns=returns, null_strategy="raise")
```

The default (`null_strategy=None`) keeps missing values in the data.

---

## Next steps

- [Cost Models](cost_models.md) — model transaction costs
- [Migration from QuantStats](MIGRATION.md) — complete API mapping
- [API Reference](api.md) — full method signatures
