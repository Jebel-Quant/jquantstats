---
icon: material/arrow-up-circle
---

# Upgrading to 0.14

Version 0.14.0 is about correct results. Many metrics were wrong for data with missing values, for data that is not daily, or for losses on the first day. Inputs that used to give wrong numbers without a warning now raise a clear error.

**Your numbers may change.** Please read the first two sections before you upgrade from 0.13.

## Before you upgrade

**Requirements:** Python 3.12 or newer (3.15 is supported) and Polars 2.0 or newer.

**An empty position or weight no longer means "sold".** `from_position` and `from_weights` now keep the units you hold. Use `0` to close a position. In `from_cash_position` and `from_risk_position`, an empty value in an existing row still counts as zero.

**These inputs now raise an error:**

| Input | What to do |
|---|---|
| Prices and positions (or weights) with different assets | Add a column of zeros for an asset you don't hold |
| A position date that the prices don't have | Remove the date, or add its prices |
| Dates that are not in ascending order, or repeated | Sort both frames, remove duplicates |
| A missing price while the asset is held | Correct it, drop the date, or pass [`max_gap`](faq.md#how-are-missing-prices-handled) |
| A price of zero or infinity while the asset is held; in `Data.from_prices`, any such price | Correct it |
| Text dates that don't start with the year, whole numbers like `20231231` | Convert them to dates first |
| Statistics of a portfolio that has lost its whole capital | Check that `aum` fits the positions |
| Returns below -100% in metrics that compound | Correct them, or use `compounded=False` where offered |
| Negative `cost_per_unit` or `realized_costs`; invalid windows, periods, quantiles or counts | Pass a valid value |

**Renamed and deprecated:**

- The report row "Avg Drawdown" is now "Avg Underwater Drawdown". The value is the same.
- `interpolate()` is deprecated and will be removed in the next minor release. Use `max_gap`.
- `Data.from_prices` no longer accepts `null_strategy="forward_fill"`. Use `max_gap`.
- `np.random.seed()` no longer affects the Monte Carlo statistics. Pass `seed=`.

## Results that change

**For all data**

- **Drawdowns** start from the initial capital, so a loss on the first day counts. Returns of -10%, +2%, +2%, +2%, +1% used to have a maximum drawdown of 0%; now it is -10%.
- **Monthly returns** belong to the month of their date. The first trading day of a month was often counted in the wrong month. In a test with ten years of weekday returns, 116 of 120 months were wrong. Weeks, quarters and years follow the same rule.
- **`probabilistic_sharpe_ratio` and `sharpe_variance`** use the published formulas, with skewness and kurtosis.
- **Reports** apply the `rf` you pass to the risk-adjusted ratios. "Gain/Pain (1M)" is no longer blank.

**For weekly, monthly and other data that is not daily**

- **Reports** are annualised with the frequency of the data instead of 252 days. In a test with 300 weekly returns, the reported CAGR was 5.7% and is now 1.2%. Daily data changes slightly.

**For data with missing values**

- **NaN counts as missing**, like null, and the metrics skip it.
- **Sharpe, Sortino, volatility and other annualised metrics** count returns, not rows. Daily returns with empty rows on weekends had a Sharpe ratio of 2.18 in one test; now it is 1.84, the same as without the empty rows.
- **Rolling metrics, streaks, autocorrelations and capture ratios** skip missing returns.
- **`ulcer_index`** keeps the drawdown on empty rows, and `cagr(rf=...)` subtracts the full rate.
- **Charts** leave periods without returns empty.

**For portfolios**

- **`lag()` and `smoothed_holding()`** shift and average units instead of cash amounts.
- **`cost_per_unit`** is charged per unit traded. It used to be charged on the traded value. For a cost on the traded value, use `CostModel.turnover_bps()` with `cost_adjusted_returns()`.
  See [cost models](cost_models.md).
- **Costs and turnover** count actual trades only, not price moves.
- **`correlation()`** skips days without a return.

**For special cases**

- `profit_factor` is infinite, not NaN, if there are no losses.
- Ratios of constant returns are NaN.

## New

**Performance attribution by group** (Brinson-Fachler), with or without a benchmark:

```python
portfolio.group_attribution_summary({"A": "Tech", "B": "Energy"})
portfolio.plots.group_attribution_plot({"A": "Tech", "B": "Energy"})
```

**Factor regression and Sharpe ratio tests:**

```python
data.stats.factor_regression(factors)  # alpha, betas and t-statistics
data.stats.deflated_sharpe_ratio(n_trials=20)
data.stats.min_track_record_length()
```

**Missing prices:** `max_gap` carries the last price over short gaps, and a longer gap stays a gap:

```python
Portfolio.from_position(prices, position, aum=1e6, max_gap=2)
Data.from_prices(prices, max_gap=2)
```

**Also new:**

- **Positions and weights may skip dates.** Monthly weights fit daily prices, and units are kept in between.
- **Delisted assets** no longer stop `from_weights`. A position without further prices keeps its last value.
- **`compounding=True`** works in `from_position` and `from_risk_position`.
- **`seed=`** makes the Monte Carlo methods repeatable.
- **Dates and datetimes can be mixed**, for example Polars returns with a pandas benchmark.
- **All methods accept the same frequency names**, such as `"ME"` and `"monthly"`.
- **Data without dates:** charts show row numbers instead of dates in 1970, and methods that need dates say so.
- **`from_weights`** simulates monthly rebalancing about three times faster. The whole call gains about 5%.

## Web API

- Common mistakes in uploaded files are explained in the response.
- Dates must be written year first (`2023-12-31`). Day-first files are rejected.
- Uploads are read only up to the size limit, and unexpected errors return 500 instead of 400.

## Documentation

- A new notebook, `positions_step_by_step.py`, follows prices, weights and units through a small example.
- The getting-started page, the [FAQ](faq.md) and the [QuantStats migration guide](MIGRATION.md) are corrected.

The [changelog](changelog.md) lists every change.
