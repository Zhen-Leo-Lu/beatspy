# Stock Selection Strategy — Backtesting & Paper-Testing Platform

## Purpose

Build a **layered platform** for developing, backtesting, and paper-testing stock selection strategies on S&P 500 constituents.

**Core use case:** "Invest equal weight in the top 10 scoring stocks every week for 3 months. Did it beat the S&P 500?"

Design priorities: **reproducibility, modularity, and honest evaluation** — every result must be traceable to data and free of look-ahead bias.

Not financial advice. Research and education only.

---

## Architecture overview

```
┌─────────────────────────────────────────────────────────┐
│                    Streamlit UI / CLI                    │
├─────────────────────────────────────────────────────────┤
│  STRATEGY LAYER    backtest · paper trade · compare     │
├─────────────────────────────────────────────────────────┤
│  MODEL LAYER       score · rank · select                │
├─────────────────────────────────────────────────────────┤
│  FEATURE LAYER     momentum · growth · quality ·        │
│                    valuation · risk                      │
├─────────────────────────────────────────────────────────┤
│  DATA LAYER        prices · financials · universe ·     │
│                    SQLite (beatspy.db)                │
└─────────────────────────────────────────────────────────┘
```

Each layer depends only on the layer below it. Layers communicate through DataFrames and simple Python objects — no framework lock-in.

---

## 1. Data layer

### 1.1 Storage

**SQLite** — single file at `data/beatspy.db`. Zero setup, ships with Python, ~25 MB/year for all data.

### 1.2 Schema

```sql
-- S&P 500 membership, refreshed monthly
universe (
    ticker       TEXT NOT NULL,
    company_name TEXT,
    sector       TEXT,          -- GICS sector for diversification analysis
    added_at     TEXT NOT NULL,  -- ISO date when first seen
    removed_at   TEXT,           -- ISO date if dropped from index
    PRIMARY KEY (ticker, added_at)
)

-- Daily OHLCV from Yahoo Finance (1 year rolling, ~126K rows)
prices (
    ticker  TEXT    NOT NULL,
    date    TEXT    NOT NULL,  -- YYYY-MM-DD
    open    REAL,
    high    REAL,
    low     REAL,
    close   REAL    NOT NULL,
    volume  INTEGER,
    PRIMARY KEY (ticker, date)
)

-- Quarterly income statement + cash flow metrics
financials (
    ticker      TEXT NOT NULL,
    period_end  TEXT NOT NULL,  -- quarter end date
    metric      TEXT NOT NULL,  -- e.g. TotalRevenue, GrossProfit, DilutedEPS, FreeCashFlow
    value       REAL,
    fetched_at  TEXT NOT NULL,  -- when we fetched this (point-in-time tracking)
    PRIMARY KEY (ticker, period_end, metric)
)

-- Computed features per ticker per run (output of feature layer)
features (
    run_id    TEXT NOT NULL,
    ticker    TEXT NOT NULL,
    feature   TEXT NOT NULL,  -- e.g. momentum, growth, quality, valuation, risk
    raw_value REAL,
    pct_rank  REAL,           -- percentile rank within this run
    PRIMARY KEY (run_id, ticker, feature)
)

-- Scores and rankings per run (output of model layer)
scores (
    run_id  TEXT NOT NULL,
    ticker  TEXT NOT NULL,
    score   REAL NOT NULL,
    rank    INTEGER NOT NULL,
    PRIMARY KEY (run_id, ticker)
)

-- Run metadata
runs (
    run_id          TEXT PRIMARY KEY,  -- UUID
    run_at          TEXT NOT NULL,     -- ISO timestamp
    as_of_date      TEXT NOT NULL,     -- market date this run represents
    model_name      TEXT NOT NULL,     -- e.g. "linear_v1"
    model_config    TEXT,              -- JSON of weights and params
    tickers_total   INTEGER,
    tickers_scored  INTEGER,
    missing_data    TEXT               -- JSON summary
)

-- Strategy simulation results
portfolios (
    strategy_id  TEXT NOT NULL,
    rebalance_date TEXT NOT NULL,  -- date portfolio was constructed
    run_id       TEXT NOT NULL,    -- which scoring run drove this
    ticker       TEXT NOT NULL,
    weight       REAL NOT NULL,    -- portfolio weight (e.g. 0.10 for equal-weight top 10)
    PRIMARY KEY (strategy_id, rebalance_date, ticker)
)

-- Daily portfolio value for each strategy simulation
portfolio_values (
    strategy_id TEXT NOT NULL,
    date        TEXT NOT NULL,
    portfolio_value REAL NOT NULL,  -- normalized to 1.0 at start
    benchmark_value REAL NOT NULL,  -- SPY, also normalized to 1.0
    PRIMARY KEY (strategy_id, date)
)

-- Strategy metadata
strategies (
    strategy_id   TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    description   TEXT,
    config        TEXT NOT NULL,  -- JSON: {model, top_n, weighting, rebalance_freq, ...}
    start_date    TEXT NOT NULL,
    end_date      TEXT,           -- NULL for paper trades (ongoing)
    mode          TEXT NOT NULL,  -- "backtest" or "paper"
    created_at    TEXT NOT NULL
)

```

### 1.3 Data fetchers

| Fetcher | Source | What it stores | Refresh cadence |
|---------|--------|---------------|-----------------|
| `universe` | Wikipedia | Tickers + sectors | Monthly |
| `prices` | yfinance `.history()` | Daily OHLCV | Daily (incremental) |
| `financials` | yfinance `.get_income_stmt()`, `.get_cashflow()` | Quarterly metrics | Weekly |

All fetchers are **incremental** — they check what's already in the DB and only fetch missing data. Rate limiting with backoff is handled at this layer.

### 1.4 Point-in-time discipline

For backtesting to be valid, the data layer must never leak future information:

- **Prices**: only use close prices on or before the as-of date.
- **Financials**: use the `fetched_at` timestamp, not `period_end`. A Q4 report filed on Feb 15 isn't available on Dec 31. (Limitation: yfinance doesn't provide filing dates, so we approximate with a **60-day lag** from period_end as a conservative buffer.)

---

## 2. Feature layer

### 2.1 Design

Each feature is a Python class implementing:

```python
class Feature(ABC):
    name: str                          # e.g. "momentum"
    higher_is_better: bool             # controls percentile direction
    requires_live_data: bool = False   # True = can't be used in backtests

    @abstractmethod
    def compute(self, ticker: str, as_of_date: date, db: Database) -> float | None:
        """Compute raw feature value using only data available on as_of_date."""
```

The feature layer reads from the data layer (SQLite) and returns raw values. It does **not** normalize — normalization belongs to the model layer.

### 2.2 Features

| Feature | Input data | Formula | Backtestable? |
|---------|-----------|---------|---------------|
| **Momentum** | prices | `(close[T-21] / close[T-84]) - 1` (skip recent month) | Yes |
| **Growth** | financials | YoY revenue growth (same quarter, 4Q apart); fallback to EPS | Yes (with lag approximation) |
| **Quality** | financials | Gross margin `= gross_profit / revenue`; fallback: FCF > 0 | Yes (with lag approximation) |
| **Valuation** | financials | Earnings yield `= 1 / PE` (forward preferred, trailing fallback) | Partially (PE changes with price) |
| **Risk** | prices | Annualized volatility of daily returns (63-day window) | Yes |

New features (e.g. sentiment, dividend yield) can be added later by implementing the `Feature` ABC and registering in the feature registry. No other code needs to change.

### 2.3 Feature registry

A central registry maps feature names to classes. The model layer requests features by name; the registry handles instantiation and bulk computation across all tickers.

---

## 3. Model layer

### 3.1 Design

A model takes a DataFrame of raw feature values and outputs a score per ticker:

```python
class ScoringModel(ABC):
    name: str

    @abstractmethod
    def score(self, raw_features: pd.DataFrame) -> pd.Series:
        """Given raw features (tickers × features), return score per ticker."""
```

### 3.2 Current model: `linear_v1`

Percentile-normalize each feature, impute missing values with median, apply linear weights:

```
Score = 0.30 × momentum
      + 0.25 × growth
      + 0.15 × valuation
      + 0.15 × quality
      − 0.15 × risk
```

- Risk is **subtracted** (higher volatility → lower score).
- All 5 features are fully backtestable.
- Weights are initial values; the whole point of backtesting is to evaluate and refine them.

### 3.3 Model configuration

Weights and parameters are stored as JSON in the `runs` table. This means every historical run records exactly which model config produced it — you can compare how different weights would have ranked the same data.

### 3.4 Future models

The ABC makes it easy to add alternatives without touching existing code:
- Different weight schemes
- Sector-neutral scoring (rank within GICS sector, then blend)
- ML-based models (e.g., gradient-boosted trees on historical feature → forward return data, once enough data accumulates)

---

## 4. Strategy layer

This is the new core. A strategy defines **what to buy, when, and how much**.

### 4.1 Design

```python
class Strategy(ABC):
    name: str

    @abstractmethod
    def select_portfolio(self, scores: pd.Series, as_of_date: date) -> dict[str, float]:
        """Given ranked scores, return {ticker: weight} for the portfolio."""

    @abstractmethod
    def rebalance_dates(self, start: date, end: date) -> list[date]:
        """Return dates when the portfolio should be rebalanced."""
```

### 4.2 Built-in strategies

**Top-N equal weight** (the primary use case):
- Select top N tickers by score
- Assign equal weight (1/N) to each
- Rebalance weekly (every Monday) or monthly

**Top-N score-weighted**:
- Same selection, but weight proportional to score

**Configuration** (stored in `strategies.config` as JSON):
```json
{
    "model": "linear_v1",
    "model_config": {"W_MOMENTUM": 0.30, "W_GROWTH": 0.25, ...},
    "top_n": 10,
    "weighting": "equal",
    "rebalance_freq": "weekly",
    "features": ["momentum", "growth", "valuation", "quality", "risk"],
    "benchmark": "SPY"
}
```

### 4.3 Backtesting engine

Walk-forward simulation:

```
for each rebalance_date in schedule:
    1. Compute features using data available on rebalance_date only
    2. Run model → scores
    3. Apply strategy → portfolio weights
    4. Store portfolio in DB

After all rebalance dates:
    5. Compute daily portfolio value:
       - Between rebalances, portfolio value = Σ(weight_i × price_i(t) / price_i(rebalance))
    6. Compute benchmark (SPY buy-and-hold) over same period
    7. Calculate performance metrics
```

**Look-ahead bias prevention**: The engine passes `as_of_date` to every feature computation. Features must only read data with `date <= as_of_date`. Financials use the 60-day lag rule.

### 4.4 Paper trading

Same mechanics as backtesting, but:
- `end_date` is NULL (ongoing)
- Each week the pipeline runs, it records the new portfolio
- Daily portfolio values are updated from live prices
- Performance is tracked in real-time

The paper trade is just a special case of the backtesting engine where the end date is "today" and keeps advancing.

### 4.5 Transaction cost modeling (future)

For now, assume zero transaction costs. Realistic modeling can be added later:
- Commission: $0 (most brokers)
- Spread: ~0.01–0.05% per trade for S&P 500 stocks
- Slippage: use next-day open instead of same-day close

---

## 5. Evaluation & metrics

### 5.1 Performance metrics

| Metric | Formula | Purpose |
|--------|---------|---------|
| **Total return** | `(end_value / start_value) - 1` | Absolute performance |
| **Annualized return** | `(1 + total)^(252/days) - 1` | Comparable across different periods |
| **Excess return** | `strategy_return - benchmark_return` | Did we beat the index? |
| **Sharpe ratio** | `mean(excess_daily_return) / std(excess_daily_return) × √252` | Risk-adjusted return |
| **Max drawdown** | Largest peak-to-trough decline | Worst case pain |
| **Turnover** | Avg % of portfolio replaced per rebalance | Trading activity |
| **Win rate** | % of individual stock picks that beat benchmark | Signal quality |
| **Hit rate** | % of rebalance periods that beat benchmark | Strategy consistency |

### 5.2 Comparison framework

Every backtest/paper test stores daily values alongside the benchmark. The UI shows:
- Cumulative return chart (strategy vs. SPY)
- Drawdown chart
- Per-rebalance holdings and returns
- Metric summary table

### 5.3 Limitations to disclose

- **Survivorship bias**: Universe uses today's S&P 500 members. Stocks that were removed before the backtest period are excluded, which flatters results. Mitigated over time as we track adds/removals.
- **Point-in-time approximation**: Financials use a 60-day lag heuristic, not actual filing dates.
- **No transaction costs**: Results are pre-cost.

---

## 6. Outputs and UI

### 6.1 CLI commands

```bash
# Data management
beatspy data refresh              # Fetch latest prices, financials, universe
beatspy data status               # Show DB stats (row counts, freshness)

# Scoring (single run)
beatspy run                       # Score current universe, store in DB
beatspy run --as-of 2026-01-15    # Score as if it were Jan 15 (for backtests)

# Strategy
beatspy backtest --start 2025-06-01 --end 2026-03-01 --top 10 --freq weekly
beatspy paper start --top 10 --freq weekly
beatspy paper status              # Show active paper trades
beatspy compare <strategy_id_1> <strategy_id_2>
```

### 6.2 Streamlit UI

- **Dashboard tab**: Latest scoring run, top picks with factor breakdown
- **Backtest tab**: Configure and launch backtests, view results
- **Paper trades tab**: Active paper trades with live performance
- **Compare tab**: Side-by-side strategy comparison
- **Data tab**: DB health, coverage, freshness

### 6.3 JSON export

`emit_report()` remains available for CI/automation. JSON reports are a **view** on the database, not the primary storage.

---

## 7. Project structure

```
beatspy/
├── beatspy/
│   ├── __init__.py
│   ├── __main__.py              # CLI entry point
│   ├── config.py                # Global defaults and paths
│   │
│   ├── data/                    # DATA LAYER
│   │   ├── __init__.py
│   │   ├── db.py                # SQLite schema, connection, migrations
│   │   ├── universe.py          # S&P 500 membership
│   │   ├── prices.py            # Daily OHLCV
│   │   └── financials.py        # Quarterly fundamentals
│   │
│   ├── features/                # FEATURE LAYER
│   │   ├── __init__.py
│   │   ├── base.py              # Feature ABC
│   │   ├── momentum.py
│   │   ├── growth.py
│   │   ├── quality.py
│   │   ├── valuation.py
│   │   ├── risk.py
│   │   └── registry.py          # Feature discovery and bulk compute
│   │
│   ├── models/                  # MODEL LAYER
│   │   ├── __init__.py
│   │   ├── base.py              # ScoringModel ABC
│   │   ├── linear.py            # Linear weighted percentile model
│   │   └── normalize.py         # Percentile ranking, imputation
│   │
│   ├── strategy/                # STRATEGY LAYER
│   │   ├── __init__.py
│   │   ├── base.py              # Strategy ABC
│   │   ├── topn.py              # Top-N equal/score-weighted
│   │   ├── backtest.py          # Walk-forward backtesting engine
│   │   ├── paper.py             # Paper trading tracker
│   │   └── metrics.py           # Sharpe, drawdown, turnover, etc.
│   │
│   ├── pipeline.py              # Orchestration (updated)
│   └── streamlit_app.py         # UI (updated)
│
├── data/
│   └── beatspy.db            # SQLite database (gitignored)
├── tests/
├── plan.md
├── pyproject.toml
└── requirements.txt
```

---

## 8. Implementation phases

### Phase 1: Data layer + SQLite migration
- Create `db.py` with schema and connection management
- Build `prices.py`, `financials.py`, `universe.py` fetchers that write to SQLite
- Backfill 1 year of daily prices for S&P 500
- Migrate existing pipeline to read from DB instead of live yfinance calls
- Remove parquet/CSV caching (DB replaces it)

### Phase 2: Feature layer refactor
- Extract current signal logic into feature classes
- Implement `Feature` ABC and registry
- Each feature reads from SQLite via `as_of_date`
- Verify: current scoring results are identical before and after refactor

### Phase 3: Model layer refactor
- Extract scoring logic into `ScoringModel` ABC
- Implement `linear_v1` with configurable weights
- Store model config + results in DB (`runs`, `scores`, `features` tables)

### Phase 4: Strategy layer — backtesting
- Implement `Strategy` ABC and `TopNStrategy`
- Build walk-forward backtesting engine
- Compute performance metrics and benchmark comparison
- Add backtest CLI command and Streamlit tab

### Phase 5: Paper trading
- Implement paper trading as ongoing backtest
- Daily portfolio value updates
- Streamlit paper trade dashboard

### Phase 6: Polish
- Strategy comparison UI
- Historical run browser
- Sector diversification analysis
- README and documentation update

---

## Summary

The platform turns **market data** into **features**, **features** into **scores**, and **scores** into **testable portfolio strategies** — with every result stored in a local SQLite database for reproducibility, comparison, and continuous improvement.
