"""Walk-forward backtesting engine."""

from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from datetime import date, datetime, timezone

import pandas as pd

from beatspy.data.db import get_db
from beatspy.data.prices import get_prices
from beatspy.data.universe import load_tickers
from beatspy.features.registry import compute_all
from beatspy.models.base import ScoringModel
from beatspy.models.linear import LinearModel
from beatspy.strategy.base import Strategy
from beatspy.strategy.metrics import compute_summary
from beatspy.strategy.topn import TopNEqualWeight

logger = logging.getLogger(__name__)

BENCHMARK_TICKER = "SPY"


def _nearest_trading_day(target: date, conn: sqlite3.Connection) -> str | None:
    """Find the nearest trading day on or before `target` using price data."""
    row = conn.execute(
        "SELECT MAX(date) FROM prices WHERE date <= ?",
        (target.isoformat(),),
    ).fetchone()
    return row[0] if row and row[0] else None


def _daily_portfolio_value(
    portfolios_by_date: dict[str, dict[str, float]],
    rebalance_dates: list[date],
    start_date: date,
    end_date: date,
    conn: sqlite3.Connection,
) -> pd.Series:
    """Compute daily portfolio value normalized to 1.0 at start."""
    all_dates_rows = conn.execute(
        "SELECT DISTINCT date FROM prices WHERE date >= ? AND date <= ? ORDER BY date",
        (start_date.isoformat(), end_date.isoformat()),
    ).fetchall()
    trading_dates = [row[0] for row in all_dates_rows]
    if not trading_dates:
        return pd.Series(dtype=float)

    value = 1.0
    values: dict[str, float] = {}
    current_portfolio: dict[str, float] = {}
    rebalance_prices: dict[str, float] = {}
    reb_idx = 0

    for d in trading_dates:
        d_date = date.fromisoformat(d)

        # Check if we need to rebalance
        if reb_idx < len(rebalance_dates) and d_date >= rebalance_dates[reb_idx]:
            reb_key = rebalance_dates[reb_idx].isoformat()
            if reb_key in portfolios_by_date:
                # Capture current value before rebalancing
                if current_portfolio:
                    day_value = 0.0
                    for ticker, weight in current_portfolio.items():
                        row = conn.execute(
                            "SELECT close FROM prices WHERE ticker = ? AND date = ?",
                            (ticker, d),
                        ).fetchone()
                        if row and row[0] and ticker in rebalance_prices:
                            day_value += weight * (row[0] / rebalance_prices[ticker])
                    if day_value > 0:
                        value = value * day_value

                current_portfolio = portfolios_by_date[reb_key]
                rebalance_prices = {}
                for ticker in current_portfolio:
                    row = conn.execute(
                        "SELECT close FROM prices WHERE ticker = ? AND date = ?",
                        (ticker, d),
                    ).fetchone()
                    if row and row[0]:
                        rebalance_prices[ticker] = row[0]
            reb_idx += 1

        # Compute today's value
        if current_portfolio and rebalance_prices:
            day_value = 0.0
            for ticker, weight in current_portfolio.items():
                row = conn.execute(
                    "SELECT close FROM prices WHERE ticker = ? AND date = ?",
                    (ticker, d),
                ).fetchone()
                if row and row[0] and ticker in rebalance_prices:
                    day_value += weight * (row[0] / rebalance_prices[ticker])
                elif ticker in rebalance_prices:
                    day_value += weight
            values[d] = value * day_value if day_value > 0 else value
        else:
            values[d] = value

    return pd.Series(values, dtype=float)


def _daily_benchmark_value(
    start_date: date,
    end_date: date,
    conn: sqlite3.Connection,
    ticker: str = BENCHMARK_TICKER,
) -> pd.Series:
    """Benchmark (SPY) value normalized to 1.0 at start."""
    df = get_prices(ticker, start_date.isoformat(), end_date.isoformat(), conn=conn)
    if df.empty:
        return pd.Series(dtype=float)
    close = df["close"]
    normalized = close / close.iloc[0]
    return pd.Series(normalized.values, index=[d.strftime("%Y-%m-%d") for d in close.index])


def run_backtest(
    start_date: date,
    end_date: date,
    strategy: Strategy | None = None,
    model: ScoringModel | None = None,
    conn: sqlite3.Connection | None = None,
    name: str | None = None,
    progress_callback: callable | None = None,
) -> dict:
    """Run a walk-forward backtest and store results in the DB.

    Returns a summary dict with metrics and the strategy_id.
    """
    strat = strategy or TopNEqualWeight()
    mdl = model or LinearModel()
    strategy_id = str(uuid.uuid4())[:12]
    bt_name = name or f"backtest_{strat.name}_{start_date}"

    def _run(c: sqlite3.Connection) -> dict:
        tickers = load_tickers(c)
        rebalance_dates = strat.rebalance_dates(start_date, end_date)

        if not rebalance_dates:
            logger.warning("No rebalance dates in range %s to %s", start_date, end_date)
            return {"strategy_id": strategy_id, "error": "no rebalance dates"}

        logger.info(
            "Backtest: %s, %d rebalance dates from %s to %s",
            bt_name, len(rebalance_dates), rebalance_dates[0], rebalance_dates[-1],
        )

        portfolios_by_date: dict[str, dict[str, float]] = {}
        portfolios_list: list[dict[str, float]] = []

        for idx, reb_date in enumerate(rebalance_dates):
            logger.info("Rebalance %d/%d: %s", idx + 1, len(rebalance_dates), reb_date)
            if progress_callback:
                progress_callback(idx, len(rebalance_dates), reb_date)

            raw_features = compute_all(tickers, reb_date, c, backtestable_only=True)
            scored = mdl.score(raw_features)
            portfolio = strat.select_portfolio(scored, reb_date)

            portfolios_by_date[reb_date.isoformat()] = portfolio
            portfolios_list.append(portfolio)

            # Store run
            run_id = f"{strategy_id}_{reb_date.isoformat()}"
            c.execute(
                "INSERT OR REPLACE INTO runs (run_id, run_at, as_of_date, model_name, model_config, "
                "tickers_total, tickers_scored) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (run_id, datetime.now(timezone.utc).isoformat(), reb_date.isoformat(),
                 mdl.name, json.dumps(mdl.config_dict()), len(tickers), len(scored)),
            )

            # Store portfolio
            for ticker, weight in portfolio.items():
                c.execute(
                    "INSERT OR REPLACE INTO portfolios (strategy_id, rebalance_date, run_id, ticker, weight) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (strategy_id, reb_date.isoformat(), run_id, ticker, weight),
                )
            c.commit()

        # Compute daily values
        logger.info("Computing daily portfolio values...")
        port_values = _daily_portfolio_value(
            portfolios_by_date, rebalance_dates, start_date, end_date, c,
        )
        bench_values = _daily_benchmark_value(start_date, end_date, c)

        # Store daily values
        for d in port_values.index:
            bv = float(bench_values.get(d, 1.0)) if d in bench_values.index else 1.0
            c.execute(
                "INSERT OR REPLACE INTO portfolio_values (strategy_id, date, portfolio_value, benchmark_value) "
                "VALUES (?, ?, ?, ?)",
                (strategy_id, d, float(port_values[d]), bv),
            )

        # Store strategy metadata
        config = {
            "model": mdl.config_dict(),
            "strategy": strat.config_dict(),
            "benchmark": BENCHMARK_TICKER,
        }
        c.execute(
            "INSERT OR REPLACE INTO strategies "
            "(strategy_id, name, description, config, start_date, end_date, mode, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (strategy_id, bt_name, f"Backtest from {start_date} to {end_date}",
             json.dumps(config), start_date.isoformat(), end_date.isoformat(),
             "backtest", datetime.now(timezone.utc).isoformat()),
        )
        c.commit()

        # Compute metrics
        port_ts = pd.Series(port_values.values, index=pd.to_datetime(port_values.index))
        bench_ts = pd.Series(bench_values.values, index=pd.to_datetime(bench_values.index))
        summary = compute_summary(
            port_ts, bench_ts,
            rebalance_dates=rebalance_dates,
            portfolios_list=portfolios_list,
        )
        summary["strategy_id"] = strategy_id
        summary["name"] = bt_name
        summary["start_date"] = start_date.isoformat()
        summary["end_date"] = end_date.isoformat()
        summary["rebalance_count"] = len(rebalance_dates)

        return summary

    if conn is not None:
        return _run(conn)
    with get_db() as c:
        return _run(c)
