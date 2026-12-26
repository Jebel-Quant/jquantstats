---
icon: material/help-circle
---

# FAQ & Troubleshooting

Answers to the errors and questions users hit most often. If your problem
isn't covered here, please [open an issue](https://github.com/jebel-quant/jquantstats/issues).

---

## Errors

### `NullsInReturnsError: DataFrame 'returns' contains null values …`

You passed `null_strategy="raise"`, and a value is missing. By default, missing
values are accepted and the statistics skip them. To handle them explicitly, pick
another strategy:

```python
data = Data.from_returns(returns=df, null_strategy="drop")  # drop rows with any null
data = Data.from_returns(returns=df, null_strategy="forward_fill")  # interior forward-fill
```

For `Data.from_prices` the strategies are `"raise"` and `"drop"`. It drops the
date before it computes returns, so the price move across the gap is kept. To
fill short gaps instead, see [`max_gap`](#how-are-missing-prices-handled). A
price of zero or infinity raises `UnusablePriceError`.

Or clean the frame yourself before construction. See
[NaN vs null semantics](#what-is-the-difference-between-nan-and-null) below —
they are *not* the same thing.

### `NonNumericColumnError: Column … of … has the type String …`

`Data` treats every column except the dates as an asset. Remove a label column,
or cast numbers that are stored as text:

```python
import polars as pl

returns = returns.drop("label").with_columns(pl.col("A").cast(pl.Float64))
```

### `MissingRiskFreeRateError: 'rf' has no rate for … date(s) …`

A risk-free rate that is passed as a frame needs a rate for every date of the
returns. If you have monthly rates, carry each one forward first:

```python
rf = returns.select("date").join_asof(monthly_rates, on="date")
```

### `AttributeError: No benchmark data available`

You called a benchmark-relative metric (e.g. `greeks`, `r_squared`,
`information_ratio`) on a `Data` object built without a benchmark:

```python
data = Data.from_returns(returns=df, benchmark=benchmark_df)  # <- required
```

### `ValueError: Index must be monotonically increasing`

Your date column is unsorted. Sort before construction:

```python
df = df.sort("Date")
```

### `ValueError: Index must contain at least two timestamps`

Statistics need at least two observations — single-row (or empty) input is
rejected at construction time rather than producing NaN everywhere.

### `DateMismatchError: … has the date …, which prices does not have`

Every date of the positions (or weights) must also be in the prices. The reverse
is not needed: positions may skip dates, so monthly positions fit daily prices.

- Cash, unit and risk positions keep their last value until the next row. Before
  the first row nothing is held. To close a position, set it to zero.
- An empty value in an existing row keeps the last units in `from_position`. For
  cash and risk positions it counts as zero.
- `from_weights` does not rebalance on a skipped date.

Nothing is held on days without a price: there every position is empty, also one
that you submit. A kept position continues with the next price. See
[missing prices](#how-are-missing-prices-handled).

If one of the frames has no dates, they are paired by position and need the same
number of rows. A date that occurs twice raises `DuplicateDateError`, and dates
that do not run from old to new raise `UnsortedDatesError`.

### `ValueError: No overlapping dates between returns and benchmark`

Returns and benchmark are joined on dates (inner join). If the two frames
share no dates, there is nothing to compare. A common cause is a time of day in
only one of them: `2024-01-02 16:00` is not the date `2024-01-02`. Remove the
time with `pl.col("date").dt.date()` if each day has one row.

Dates and datetimes can be mixed, so Polars returns with plain dates fit a pandas
benchmark. If only one of two datetime columns has a time zone, you get a
`TimeZoneMismatchError` that says how to change it.

### `AssetMismatchError: … and prices must have the same assets`

Every numeric column is an asset and must be in both frames, as numbers. The
error lists the columns that are missing or stored as text in one of them, for
example because of a misspelled name. For an asset that you do not hold, add a
position (or weight) of zero. Text columns such as labels may be in only one frame.

If you pass an expression, it must cover every asset, as
`pl.exclude("date")` or `pl.col("A", "B")` do. To give each asset its own rule, pass a frame such as
`prices.select("date", pl.col("A") * 2, pl.col("B") * 3)`.

### `UnpricedAssetError: Asset … has no price at …`

The profit of an asset needs a price in every row between its first and its
last one. A missing price in between raises this error, and so does a price of
zero or infinity, for every asset that the portfolio holds at any time. The error
comes when the profit is first needed (`profit`, `stats`, `report`), not at
construction. Negative prices are accepted, as some futures have them.

Correct the price at its source, [fill short gaps](#how-are-missing-prices-handled),
or drop the date from both frames, so that the next profit covers the whole gap:

```python
import polars as pl

keep = prices["A"].is_not_null()
prices, positions = prices.filter(keep), positions.filter(keep)
```

### `InfinitePositionError: The position in … is infinite at …`

`from_risk_position` divides by the volatility of the asset, which is zero while
its price does not move. Pass `vol_cap` to set a lower bound for it.

### `DatesRequiredError: … needs dates, but the data has none`

Data with row numbers instead of dates has no calendar months or years. These
need a `pl.Date` or `pl.Datetime` column:

- `stats.monthly_returns` and `stats.distribution`
- `plots.snapshot`, `plots.monthly_heatmap`, `plots.monthly_returns`,
  `plots.yearly_returns` and `plots.distribution`

`stats.monthly_win_rate` is NaN without dates. `stats.annual_breakdown` works, and
counts every 252 rows as a year. A report leaves out the charts that need dates.

In a `Portfolio`, only the table `monthly` and the chart `monthly_returns_heatmap`
need dates. All other charts are drawn over row numbers without them.

---

## Questions

### What must my date column be called?

Anything — it is found by type, not by name. Each input frame's first temporal
column becomes the date axis, so `Date`, `timestamp` and `dt` all work, and
returns, benchmark and risk-free frames need not agree on a label.

On the resulting object the column is always `date`, whichever route built it:

```python
data.index["date"]  # Data.from_returns / from_prices
pf.data.index["date"]  # a Portfolio's Data bridge
data.date_col  # ['date'] — the supported way to read the name
```

Pass `date_col="…"` to nominate a column explicitly. A date-free
(integer-indexed) frame *requires* it — there is no temporal column to detect —
and that index keeps its own name, since calling an integer axis `date` would
be a lie.

### Can my dates be text or whole numbers?

Text works when the year comes first, as in `2023-12-31`. `Portfolio` finds such
a column by itself; `Data` needs `date_col="…"`. Other text and whole numbers
that look like dates raise `InvalidDateColumnError`, so convert them first:

```python
frame.with_columns(pl.col("date").str.to_date("%m/%d/%Y"))  # 12/31/2023
frame.with_columns(pl.col("date").cast(pl.String).str.to_date("%Y%m%d"))  # 20231231
```

Plain row numbers (0, 1, 2, …) are accepted as an undated index. Annualised
statistics then assume 252 periods per year. In a `Portfolio` the column must be
called `date`, in any capitalisation. A whole-number column with another name,
such as `index` or `row`, is an asset, so drop it or rename it to `date`. In
`Data`, name the column with `date_col="…"`.

### Why do I get `CapitalLostError`?

The portfolio's NAV reaches zero or below, usually because `aum` is too small
for the positions. Growth rates, drawdowns and ratios are undefined from then
on, so `stats`, `data` and `report` raise instead of returning misleading
numbers. The NAV itself (`nav_accumulated`, `drawdown`) stays available.

### What happens with returns below -100%?

Statistics that compound returns, such as `cagr`, `comp` and `max_drawdown`,
raise `ReturnBelowMinusOneError`, and so do the reports and the charts that
compound. A value that has gone below zero has no growth rate. Statistics that
do not compound (`sharpe`, `volatility`, `avg_return`, …) still work, and
`compounded=False` adds returns up instead where a method offers it. A return of
exactly -100% is a total loss and is accepted.

### How are missing prices handled?

`max_gap` sets how many consecutive missing prices of an asset may be filled. It
defaults to 0, so nothing is filled unless you ask for it. `Data.from_prices` and
the `from_...` constructors of `Portfolio` have it:

```python
data = Data.from_prices(prices, max_gap=2)
portfolio = Portfolio.from_position(prices, position, aum=1e6, max_gap=2)
```

- The last price is carried forward, so no future price is used. The return is
  zero in the gap, and the move is booked when the price returns.
- A gap counts rows, not calendar days. A date that is not in the table at all is
  not a gap.
- A gap longer than `max_gap` is not filled at all. In a portfolio that holds the
  asset, it raises an error. `Data.from_prices` applies its `null_strategy`,
  which leaves the returns next to the gap empty by default.
- Prices missing before the first or after the last one are never filled.
- `Portfolio.from_weights` may rebalance in a filled gap, and then trades at the
  price that was carried forward.
- An empty weight keeps the units in `Portfolio.from_weights`; use zero to sell.
- Without a price, `Portfolio.from_weights` ignores the weight of the asset and
  does not trade it. Units that are held already are kept: they are empty on days
  without a price and continue with the next one. After a delisting they keep
  their last value, which stays part of the NAV but is not reinvested.
- `Portfolio.from_cash_position` fills the prices only. A cash position that is
  missing in the gap still counts as zero, which loses the move across the gap.
  If you computed it from the prices, use `from_position` instead.

### What is the difference between NaN and null?

- **`null`** (Polars missing value) — "no observation". Accepted by default, and
  skipped by the statistics. Pass a `null_strategy` to reject or remove it.
- **`NaN`** (IEEE-754 float) — "computed, but indeterminate". In the returns or
  prices that you pass in, it counts as missing, exactly like `null`. As the
  result of a metric it means that the value is mathematically undefined (zero
  variance, empty tail, …).

QuantStats (pandas) blurs this distinction; jquantstats keeps it. The
[migration guide](MIGRATION.md) has a full comparison.

### Can I pass pandas DataFrames?

Yes. `from_returns` / `from_prices` accept any
[narwhals-compatible](https://narwhals-dev.github.io/narwhals/) frame
(pandas, Polars, PyArrow, …) and convert it internally. Results are always
Polars.

### Why is my Sharpe ratio NaN?

Zero dispersion. Constant returns (including all-zero) have no meaningful
mean/std ratio, so jquantstats returns NaN instead of an absurdly large
number. The same guard applies to `trading_cost_impact`.

### Why is my Kelly criterion (or another metric) NaN?

NaN means "mathematically indeterminate for this data", not "bug". Common
cases:

- **`kelly_criterion`** — needs both winning *and* losing periods; a strategy
  with no losses (or no wins) has no defined Kelly fraction.
- **`payoff_ratio`** — undefined without losses. `profit_factor` is infinite then,
  as it divides the total gain by a total loss of zero.
- **`hhi_positive` / `hhi_negative`** — need at least three positive
  (resp. negative) returns.
- **Anything ratio-like** — NaN when the denominator has no observations.

When a metric is NaN, inspect the inputs it needs (e.g.
`data.returns.filter(pl.col("Asset") < 0).height` for loss-dependent metrics).

### Why does my process pool hang on Linux?

Before Python 3.14, Linux starts worker processes with `fork`. That can
deadlock with the threads of Polars, on which jquantstats is built. Start the
workers with `spawn` instead:

```python
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

context = multiprocessing.get_context("spawn")
pool = ProcessPoolExecutor(mp_context=context)
```

With `spawn`, the code that creates the pool must be under
`if __name__ == "__main__":`. The Polars documentation has more on
[multiprocessing](https://docs.pola.rs/user-guide/misc/multiprocessing/).

### How do I deploy the web API safely?

The `[web]` extra ships a FastAPI app (`api/app.py`) with hardening built in
(upload limits, rate limiting, deny-by-default CORS). Configure via env vars:

| Variable | Effect | Default |
|---|---|---|
| `JQS_API_KEY` | require this value in the `X-API-Key` header | unset (auth off) |
| `JQS_CORS_ORIGINS` | comma-separated allowed origins | deny all cross-origin |
| `JQS_RATE_LIMIT_MAX_REQUESTS` | requests per client per window | 30 |
| `JQS_RATE_LIMIT_WINDOW_SECONDS` | sliding-window length | 60 |

!!! warning "Scaling beyond one instance"
    The built-in rate limiter is **per-process**. If you run multiple
    instances behind a load balancer, add a shared limiter in front
    (reverse proxy or Redis-backed) — the in-process one will not coordinate
    across instances.

To rate-limit at the edge with nginx, define a shared zone keyed by client IP
and apply it to the report endpoint (30 requests/minute mirrors the
in-process default):

```nginx
limit_req_zone $binary_remote_addr zone=jqs:10m rate=30r/m;

server {
    location / {
        limit_req zone=jqs burst=10 nodelay;
        limit_req_status 429;
        proxy_pass http://jquantstats-upstream;
    }
}
```

The in-process limiter then acts as defense-in-depth behind the proxy; you
can raise `JQS_RATE_LIMIT_MAX_REQUESTS` so the edge limit is the binding one.
On platforms without an edge proxy (e.g. Railway), keep the service at a
single replica or front it with a CDN/WAF rate rule.

### Can `rf` be an integer? A Series?

`rf=0` (int) works — it is coerced to float. A time-varying risk-free rate
is passed as a two-column frame (date + rate); if the rate column isn't
named `"rf"` it is renamed internally with a warning.

### How do I migrate from QuantStats?

See the [migration guide](MIGRATION.md) — it maps every QuantStats function
to its jquantstats equivalent and lists the intentional behavioral
differences.

### Why did my numbers change after an upgrade?

Version 0.14.0 corrects many metrics, mainly for data with missing values and for
data that is not daily. [Upgrading to 0.14](upgrading_0.14.md) lists what changes
and which inputs now raise an error.

### Which imports are stable?

Only top-level imports (`from jquantstats import Portfolio, Data, CostModel`)
are covered by the semantic-versioning guarantee. Underscore-prefixed modules
are private. See [API Stability](STABILITY.md).
