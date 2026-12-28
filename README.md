# Stock Return Prediction Using ML on Classical Quantitative Factors

A machine learning system that predicts which S&P 500 stocks will outperform the market each month, trained on four classical quantitative factors, and evaluated through a rigorous walk-forward simulation across 20 years of market data.

---

## Problem Statement

Given a universe of S&P 500 stocks, can a LightGBM model trained on classical factor scores predict monthly cross-sectional stock returns well enough to generate a long-short portfolio with a Sharpe ratio above 1.0 — and is that result statistically significant?

---

## Results

238 out-of-sample months (formation dates February 2004 to November 2023), long-short decile portfolio, 10 bps one-way transaction cost.

| Model | Mean rank IC | IC t-stat | Gross Sharpe | Net Sharpe | Net annual return | Net max drawdown |
|---|---|---|---|---|---|---|
| LightGBM | 0.031 | 3.55 | 1.02 | 0.84 | 12.3% | -17.8% |
| Ridge regression | 0.033 | 3.09 | 0.81 | 0.70 | 13.8% | -29.7% |
| Momentum only | -0.008 | -0.66 | -0.36 | -0.41 | -9.2% | -89.1% |

LightGBM has the best risk-adjusted result. Ridge regression earns a higher return and a similar IC, with much larger drawdowns. Neither model's hyperparameters were tuned. Sharpe here is annualized return divided by annualized volatility, with no risk-free rate.

---

## My extensions

This is a fork of a [team project](https://github.com/Atharv-2032/factor_stock_model). Added here afterwards:

- **Removed backward filling of prices**, which gave stocks a flat, invented history before they listed.
- **Corrected transaction costs**, which were charged at half the intended rate.
- **Fixed the yearly table**, which showed gross returns under the net heading.
- **Added baseline comparisons** (`src/compare.py`).

With the original code the saved predictions gave a net Sharpe of 1.02 and a 16.0% annual return. Removing the backfill lowers this to 0.93 and 13.6%; correcting costs as well gives 0.84 and 12.3%.

---

## Project Structure

```
factor_stock_model/
├── src/
│   ├── data.py       # download and clean price data
│   ├── factors.py    # four factors and target
│   ├── model.py      # walk-forward loop
│   ├── evaluate.py   # rank IC, backtest, costs, metrics
│   └── compare.py    # baseline comparison
├── notebooks/run.py  # runs the pipeline
├── data/             # daily prices
├── features/         # factor table
└── outputs/          # predictions and comparison
```

---

## Setup

```bash
git clone https://github.com/Ani2708/factor_stock_model.git
cd factor_stock_model
python -m venv venv
venv\Scripts\activate        # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

## Running

```bash
python notebooks/run.py     # evaluate saved predictions
python -m src.compare       # compare with baselines
```

To rebuild a stage, set `REBUILD_DATA`, `REBUILD_FACTORS` or `REBUILD_PREDS` to `True` in `notebooks/run.py`.

---

## The Four Factors

All factors are computed from daily price data and cross-sectionally normalized to percentile ranks [0, 1] each month.

| Factor | Definition | Academic Basis |
|--------|-----------|----------------|
| Momentum | 12-month trailing return, excluding last month | Jegadeesh & Titman (1993) |
| Reversal | Prior month return, inverted | Short-term mean reversion |
| Low Volatility | 60-day return std dev, inverted | Low-volatility anomaly |
| Size | Log price, inverted (proxy for market cap) | Fama & French (1993) |

---

## Methodology

### Walk-Forward Validation

Standard cross-validation cannot be applied to time-series data — randomly shuffling observations leaks future information into training. Walk-forward validation is used instead:

```
Round 1:   train to Jan 2004  →  predict from Feb 2004
Round 2:   train to Feb 2004  →  predict from Mar 2004
...
Round 238: train to Oct 2023  →  predict from Nov 2023
```

The model is retrained from scratch each month on all data strictly before the test month. The `<` operator on date filtering is critical — `<=` would include the test month in training (lookahead bias).

### Long-Short Portfolio

Every month, stocks are ranked by predicted return. The top 10% are bought (long) and the bottom 10% are sold short (about 37 stocks per side). The strategy holds for one month then rebalances. The portfolio is dollar neutral; its market beta has not been measured.

### Evaluation

- **Rank IC** — Spearman correlation between predicted and actual rankings, computed per month and averaged. Measures whether the model ranked stocks correctly.
- **IC t-statistic** — tests whether mean IC is statistically above zero. Above 2.0 = significant at 95% confidence.
- **Sharpe Ratio** — annualized return divided by annualized volatility. Primary strategy performance metric.
- **Max Drawdown** — largest peak-to-trough loss. Measures worst-case risk.

---

## Model

**Algorithm:** LightGBM gradient boosting regressor

```python
lgb.LGBMRegressor(
    n_estimators      = 200,
    learning_rate     = 0.05,
    max_depth         = 4,
    num_leaves        = 15,
    min_child_samples = 5,
    random_state      = 42
)
```

LightGBM was chosen for its speed on tabular data, robustness to noisy financial signals, and native SHAP support for explainability.

---

## Data

- **Universe:** S&P 500 constituent stocks (current composition)
- **Period:** January 2000 — December 2023
- **Source:** Yahoo Finance via `yfinance`
- **Clean tickers:** 378 (119 dropped due to >20% missing data)
- **Factor table:** 102,634 rows (stock × month pairs)
- **Out-of-sample predictions:** 238 months, 368 to 378 stocks each

**Known limitation:** The universe uses the current S&P 500 composition, meaning only companies that survived to 2023 are included. This survivorship bias likely inflates historical returns. A production implementation would use a point-in-time constituent list.

---

## Limitations

- **Survivorship bias** — only current S&P 500 survivors included
- **Simple cost model** — flat 10 bps per trade; no borrowing costs, slippage or market impact
- **Size proxy uses adjusted prices** — later splits and dividends change past adjusted prices, which can leak future information into this factor
- **Only 4 factors** — value and quality factors excluded due to data constraints
- **No regime detection** — model weights factors equally across all market conditions

---

## Extensions (Future Work)

- Add value (book-to-market) and quality (return on equity) factors from fundamental data
- Measure market beta and test a range of transaction costs
- Add SHAP analysis to measure factor importance across market regimes
- Use a point-in-time S&P 500 constituent list to eliminate survivorship bias
- Hyperparameter tuning with Optuna using time-aware cross-validation

---

## Course

Machine Learning — IS62
