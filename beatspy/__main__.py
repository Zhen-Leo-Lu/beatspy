"""CLI: data management, scoring, and strategy commands."""

from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv

from beatspy.config import DB_PATH


def _setup_logging(verbose: bool = False) -> None:
    import logging
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )


def _cmd_data(args: argparse.Namespace) -> None:
    from beatspy.data.db import get_db, init_db, table_summary
    from beatspy.data.financials import fetch_and_store as fetch_financials
    from beatspy.data.prices import backfill as backfill_prices
    from beatspy.data.prices import latest_date
    from beatspy.data.prices import refresh as refresh_prices
    from beatspy.data.universe import fetch_and_store as fetch_universe
    from beatspy.data.universe import load_tickers

    init_db()

    if args.data_cmd == "refresh":
        with get_db() as conn:
            print("Refreshing universe from Wikipedia...")
            tickers = fetch_universe(conn)
            print(f"  {len(tickers)} tickers")

            if args.limit:
                tickers = tickers[: args.limit]
                print(f"  Limited to {len(tickers)} tickers")

            ld = latest_date(conn)
            if ld is None or args.full:
                print(f"Backfilling 1 year of prices for {len(tickers)} tickers...")
                n = backfill_prices(tickers, period="1y", conn=conn)
            else:
                print(f"Refreshing recent prices (latest in DB: {ld})...")
                n = refresh_prices(tickers, conn=conn)
            print(f"  {n} price rows written")

            print(f"Fetching financials for {len(tickers)} tickers...")
            n = fetch_financials(tickers, conn=conn)
            print(f"  {n} financial rows written")

        print("Done.")

    elif args.data_cmd == "status":
        with get_db() as conn:
            summary = table_summary(conn)
            print(f"Database: {DB_PATH}")
            print(f"  Size: {DB_PATH.stat().st_size / 1024 / 1024:.1f} MB" if DB_PATH.exists() else "  Not created yet")
            print()
            for table, count in summary.items():
                print(f"  {table:20s} {count:>8,} rows")
            print()
            ld = latest_date(conn)
            print(f"  Latest price date:  {ld or '(none)'}")

    else:
        print("Use: beatspy data refresh | status", file=sys.stderr)


def _cmd_backtest(args: argparse.Namespace) -> None:
    from datetime import date as dt_date

    from beatspy.data.db import init_db
    from beatspy.models.linear import LinearModel
    from beatspy.strategy.backtest import run_backtest
    from beatspy.strategy.topn import TopNEqualWeight, TopNScoreWeighted

    init_db()

    start = dt_date.fromisoformat(args.start)
    end = dt_date.fromisoformat(args.end)
    weighting = getattr(args, "weighting", "equal")

    if weighting == "score":
        strat = TopNScoreWeighted(top_n=args.top, freq=args.freq)
    else:
        strat = TopNEqualWeight(top_n=args.top, freq=args.freq)

    model = LinearModel()

    print(f"Running backtest: {start} to {end}, top {args.top}, {args.freq} rebalance, {weighting} weight")
    print()

    summary = run_backtest(
        start_date=start,
        end_date=end,
        strategy=strat,
        model=model,
        name=args.name,
    )

    if "error" in summary:
        print(f"Error: {summary['error']}", file=sys.stderr)
        return

    print(f"Strategy ID:       {summary['strategy_id']}")
    print(f"Period:            {summary['start_date']} to {summary['end_date']}")
    print(f"Rebalances:        {summary['rebalance_count']}")
    print()
    print(f"Portfolio return:  {summary['total_return']:+.2%}")
    print(f"Benchmark return:  {summary['benchmark_total_return']:+.2%}")
    print(f"Excess return:     {summary['excess_return']:+.2%}")
    print(f"Sharpe ratio:      {summary['sharpe_ratio']:.2f}")
    print(f"Max drawdown:      {summary['max_drawdown']:.2%}")
    print(f"Hit rate:          {summary.get('hit_rate', 0):.1%}")
    print(f"Avg turnover:      {summary.get('avg_turnover', 0):.1%}")


def _cmd_paper(args: argparse.Namespace) -> None:
    from beatspy.data.db import init_db
    from beatspy.strategy.paper import list_paper_trades, start_paper_trade, update_paper_trade
    from beatspy.strategy.topn import TopNEqualWeight
    from beatspy.models.linear import LinearModel

    init_db()

    if args.paper_cmd == "start":
        strat = TopNEqualWeight(top_n=args.top, freq=args.freq)
        sid = start_paper_trade(strategy=strat, model=LinearModel(), name=args.name)
        print(f"Paper trade started: {sid}")

    elif args.paper_cmd == "update":
        if not args.id:
            trades = list_paper_trades()
            if not trades:
                print("No active paper trades. Start one with: beatspy paper start")
                return
            for t in trades:
                print(f"Updating {t['strategy_id']} ({t['name']})...")
                s = update_paper_trade(t["strategy_id"])
                if "error" in s:
                    print(f"  Error: {s['error']}")
                else:
                    print(f"  Return: {s['total_return']:+.2%} | Benchmark: {s['benchmark_total_return']:+.2%} | Excess: {s['excess_return']:+.2%}")
        else:
            s = update_paper_trade(args.id)
            if "error" in s:
                print(f"Error: {s['error']}")
            else:
                print(f"Return: {s['total_return']:+.2%} | Benchmark: {s['benchmark_total_return']:+.2%}")

    elif args.paper_cmd == "list":
        trades = list_paper_trades()
        if not trades:
            print("No active paper trades.")
        for t in trades:
            print(f"  {t['strategy_id']}  {t['name']}  started {t['start_date']}")


def main() -> None:
    load_dotenv()
    p = argparse.ArgumentParser(description="Stock selection strategy backtesting platform")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    # --- data ---
    d = sub.add_parser("data", help="Manage market data in SQLite")
    dsub = d.add_subparsers(dest="data_cmd", required=True)

    d_refresh = dsub.add_parser("refresh", help="Fetch/update universe, prices, financials")
    d_refresh.add_argument("--limit", type=int, default=None, help="Limit to first N tickers (for testing)")
    d_refresh.add_argument("--full", action="store_true", help="Force full 1-year price backfill")

    dsub.add_parser("status", help="Show database stats")

    # --- backtest ---
    bt = sub.add_parser("backtest", help="Run a walk-forward backtest")
    bt.add_argument("--start", required=True, help="Start date (YYYY-MM-DD)")
    bt.add_argument("--end", required=True, help="End date (YYYY-MM-DD)")
    bt.add_argument("--top", type=int, default=10, help="Number of top stocks to hold")
    bt.add_argument("--freq", choices=["weekly", "monthly"], default="weekly", help="Rebalance frequency")
    bt.add_argument("--weighting", choices=["equal", "score"], default="equal", help="Portfolio weighting")
    bt.add_argument("--name", default=None, help="Name for this backtest run")

    # --- paper ---
    pp = sub.add_parser("paper", help="Paper trading")
    psub = pp.add_subparsers(dest="paper_cmd", required=True)

    pp_start = psub.add_parser("start", help="Start a new paper trade")
    pp_start.add_argument("--top", type=int, default=10)
    pp_start.add_argument("--freq", choices=["weekly", "monthly"], default="weekly")
    pp_start.add_argument("--name", default=None)

    pp_update = psub.add_parser("update", help="Update paper trades with today's data")
    pp_update.add_argument("--id", default=None, help="Strategy ID (default: update all)")

    psub.add_parser("list", help="List active paper trades")

    args = p.parse_args()
    _setup_logging(verbose=args.verbose)

    if args.cmd == "data":
        _cmd_data(args)
    elif args.cmd == "backtest":
        _cmd_backtest(args)
    elif args.cmd == "paper":
        _cmd_paper(args)


if __name__ == "__main__":
    main()
