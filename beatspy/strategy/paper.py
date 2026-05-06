"""Paper trading: ongoing forward-looking strategy tracker."""

from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from datetime import date, datetime, timezone

import pandas as pd

from beatspy.data.db import get_db
from beatspy.data.prices import get_prices, refresh as refresh_prices
from beatspy.data.universe import load_tickers
from beatspy.features.registry import compute_all
from beatspy.models.base import ScoringModel
from beatspy.models.linear import LinearModel
from beatspy.strategy.backtest import BENCHMARK_TICKER, _daily_benchmark_value, _daily_portfolio_value
from beatspy.strategy.base import Strategy
from beatspy.strategy.metrics import compute_summary
from beatspy.strategy.topn import TopNEqualWeight

logger = logging.getLogger(__name__)


def start_paper_trade(
    strategy: Strategy | None = None,
    model: ScoringModel | None = None,
    name: str | None = None,
    conn: sqlite3.Connection | None = None,
) -> str:
    """Initialize a new paper trade. Returns strategy_id."""
    strat = strategy or TopNEqualWeight()
    mdl = model or LinearModel()
    strategy_id = f"paper_{str(uuid.uuid4())[:8]}"
    bt_name = name or f"paper_{strat.name}_{date.today()}"

    config = {
        "model": mdl.config_dict(),
        "strategy": strat.config_dict(),
        "benchmark": BENCHMARK_TICKER,
    }

    def _init(c: sqlite3.Connection) -> str:
        c.execute(
            "INSERT INTO strategies "
            "(strategy_id, name, description, config, start_date, end_date, mode, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (strategy_id, bt_name, "Paper trade (ongoing)",
             json.dumps(config), date.today().isoformat(), None,
             "paper", datetime.now(timezone.utc).isoformat()),
        )
        logger.info("Started paper trade: %s (%s)", bt_name, strategy_id)
        return strategy_id

    if conn is not None:
        return _init(conn)
    with get_db() as c:
        return _init(c)


def update_paper_trade(
    strategy_id: str,
    conn: sqlite3.Connection | None = None,
) -> dict:
    """Run today's rebalance for a paper trade and update portfolio values."""

    def _update(c: sqlite3.Connection) -> dict:
        row = c.execute(
            "SELECT config, start_date FROM strategies WHERE strategy_id = ? AND mode = 'paper'",
            (strategy_id,),
        ).fetchone()
        if not row:
            return {"error": f"Paper trade {strategy_id} not found"}

        config = json.loads(row["config"])
        start_date = date.fromisoformat(row["start_date"])
        today = date.today()

        mdl = LinearModel(weights=config["model"].get("weights"))
        strat_cfg = config["strategy"]
        strat = TopNEqualWeight(top_n=strat_cfg.get("top_n", 10), freq=strat_cfg.get("freq", "weekly"))

        tickers = load_tickers(c)

        # Compute features and score
        raw_features = compute_all(tickers, today, c)
        scored = mdl.score(raw_features)
        portfolio = strat.select_portfolio(scored, today)

        # Store today's portfolio
        run_id = f"{strategy_id}_{today.isoformat()}"
        c.execute(
            "INSERT OR REPLACE INTO runs (run_id, run_at, as_of_date, model_name, model_config, "
            "tickers_total, tickers_scored) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (run_id, datetime.now(timezone.utc).isoformat(), today.isoformat(),
             mdl.name, json.dumps(mdl.config_dict()), len(tickers), len(scored)),
        )
        for ticker, weight in portfolio.items():
            c.execute(
                "INSERT OR REPLACE INTO portfolios (strategy_id, rebalance_date, run_id, ticker, weight) "
                "VALUES (?, ?, ?, ?, ?)",
                (strategy_id, today.isoformat(), run_id, ticker, weight),
            )

        # Recompute daily values from start
        all_portfolios = c.execute(
            "SELECT DISTINCT rebalance_date FROM portfolios WHERE strategy_id = ? ORDER BY rebalance_date",
            (strategy_id,),
        ).fetchall()
        reb_dates = [date.fromisoformat(r[0]) for r in all_portfolios]

        portfolios_by_date: dict[str, dict[str, float]] = {}
        for rd in reb_dates:
            rows = c.execute(
                "SELECT ticker, weight FROM portfolios WHERE strategy_id = ? AND rebalance_date = ?",
                (strategy_id, rd.isoformat()),
            ).fetchall()
            portfolios_by_date[rd.isoformat()] = {r["ticker"]: r["weight"] for r in rows}

        port_values = _daily_portfolio_value(portfolios_by_date, reb_dates, start_date, today, c)
        bench_values = _daily_benchmark_value(start_date, today, c)

        # Clear and rewrite daily values
        c.execute("DELETE FROM portfolio_values WHERE strategy_id = ?", (strategy_id,))
        for d in port_values.index:
            bv = float(bench_values.get(d, 1.0)) if d in bench_values.index else 1.0
            c.execute(
                "INSERT INTO portfolio_values (strategy_id, date, portfolio_value, benchmark_value) "
                "VALUES (?, ?, ?, ?)",
                (strategy_id, d, float(port_values[d]), bv),
            )

        # Metrics
        port_ts = pd.Series(port_values.values, index=pd.to_datetime(port_values.index))
        bench_ts = pd.Series(bench_values.values, index=pd.to_datetime(bench_values.index))
        summary = compute_summary(port_ts, bench_ts, rebalance_dates=reb_dates)
        summary["strategy_id"] = strategy_id
        summary["today_portfolio"] = portfolio
        summary["rebalance_count"] = len(reb_dates)
        return summary

    if conn is not None:
        return _update(conn)
    with get_db() as c:
        return _update(c)


def list_paper_trades(conn: sqlite3.Connection | None = None) -> list[dict]:
    """List all active paper trades."""
    sql = "SELECT strategy_id, name, start_date, created_at FROM strategies WHERE mode = 'paper'"

    def _read(c: sqlite3.Connection) -> list[dict]:
        return [dict(row) for row in c.execute(sql).fetchall()]

    if conn is not None:
        return _read(conn)
    with get_db() as c:
        return _read(c)
