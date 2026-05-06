"""Streamlit UI: backtesting dashboard, paper trades, and data management."""

from __future__ import annotations

import json
from datetime import date, timedelta

import pandas as pd
import streamlit as st

from beatspy.config import DB_PATH
from beatspy.data.db import get_db, init_db, table_summary
from beatspy.data.prices import latest_date


def _load_strategies() -> pd.DataFrame:
    with get_db() as conn:
        return pd.read_sql_query(
            "SELECT strategy_id, name, mode, start_date, end_date, config, created_at "
            "FROM strategies ORDER BY created_at DESC",
            conn,
        )


def _load_portfolio_values(strategy_id: str) -> pd.DataFrame:
    with get_db() as conn:
        df = pd.read_sql_query(
            "SELECT date, portfolio_value, benchmark_value FROM portfolio_values "
            "WHERE strategy_id = ? ORDER BY date",
            conn,
            params=(strategy_id,),
        )
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
    return df


def _load_portfolios(strategy_id: str) -> pd.DataFrame:
    with get_db() as conn:
        return pd.read_sql_query(
            "SELECT rebalance_date, ticker, weight FROM portfolios "
            "WHERE strategy_id = ? ORDER BY rebalance_date DESC, weight DESC",
            conn,
            params=(strategy_id,),
        )


def _render_strategy_detail(strategy_id: str, name: str, mode: str) -> None:
    values = _load_portfolio_values(strategy_id)
    if values.empty:
        st.warning("No portfolio values found for this strategy.")
        return

    # Performance chart
    chart_data = values[["portfolio_value", "benchmark_value"]].rename(
        columns={"portfolio_value": "Strategy", "benchmark_value": "SPY Benchmark"}
    )
    st.line_chart(chart_data)

    # Metrics
    from beatspy.strategy.metrics import compute_summary
    port_ts = values["portfolio_value"]
    bench_ts = values["benchmark_value"]
    summary = compute_summary(port_ts, bench_ts)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Return", f"{summary['total_return']:+.2%}")
    c2.metric("Benchmark Return", f"{summary['benchmark_total_return']:+.2%}")
    c3.metric("Excess Return", f"{summary['excess_return']:+.2%}")
    c4.metric("Sharpe Ratio", f"{summary['sharpe_ratio']:.2f}")

    c5, c6 = st.columns(2)
    c5.metric("Max Drawdown", f"{summary['max_drawdown']:.2%}")
    c6.metric("Ann. Return", f"{summary.get('annualized_return', 0):+.2%}")

    # Holdings
    holdings = _load_portfolios(strategy_id)
    if not holdings.empty:
        with st.expander("Holdings by rebalance date"):
            dates = holdings["rebalance_date"].unique()
            selected = st.selectbox("Rebalance date", dates, key=f"reb_{strategy_id}")
            subset = holdings[holdings["rebalance_date"] == selected][["ticker", "weight"]]
            subset["weight"] = subset["weight"].map("{:.1%}".format)
            st.dataframe(subset, hide_index=True, use_container_width=True)


def _tab_dashboard() -> None:
    strategies = _load_strategies()
    if strategies.empty:
        st.info("No strategies yet. Run a backtest or start a paper trade from the sidebar.")
        return

    for _, row in strategies.iterrows():
        mode_icon = "B" if row["mode"] == "backtest" else "P"
        with st.expander(
            f"[{mode_icon}] {row['name']}  ({row['start_date']} → {row['end_date'] or 'ongoing'})",
            expanded=(strategies.index[0] == _),
        ):
            _render_strategy_detail(row["strategy_id"], row["name"], row["mode"])


def _tab_backtest() -> None:
    st.subheader("Run a new backtest")

    c1, c2 = st.columns(2)
    start = c1.date_input("Start date", value=date.today() - timedelta(days=180))
    end = c2.date_input("End date", value=date.today())

    c3, c4 = st.columns(2)
    top_n = c3.number_input("Top N stocks", min_value=1, max_value=50, value=10)
    freq = c4.selectbox("Rebalance frequency", ["weekly", "monthly"])

    weighting = st.selectbox("Weighting", ["equal", "score"])
    bt_name = st.text_input("Name (optional)", value="")

    if st.button("Run backtest"):
        from beatspy.models.linear import LinearModel
        from beatspy.strategy.backtest import run_backtest
        from beatspy.strategy.topn import TopNEqualWeight, TopNScoreWeighted

        if weighting == "score":
            strat = TopNScoreWeighted(top_n=int(top_n), freq=freq)
        else:
            strat = TopNEqualWeight(top_n=int(top_n), freq=freq)

        progress_bar = st.progress(0, text="Starting backtest...")
        status = st.empty()

        def _on_progress(idx: int, total: int, reb_date) -> None:
            progress_bar.progress(idx / total, text=f"Rebalance {idx + 1}/{total} — {reb_date}")
            status.caption(f"Computing features for {reb_date}...")

        summary = run_backtest(
            start_date=start,
            end_date=end,
            strategy=strat,
            model=LinearModel(),
            name=bt_name or None,
            progress_callback=_on_progress,
        )
        progress_bar.progress(1.0, text="Done!")
        status.empty()

        if "error" in summary:
            st.error(summary["error"])
        else:
            st.success(
                f"Done! Return: {summary['total_return']:+.2%} | "
                f"Benchmark: {summary['benchmark_total_return']:+.2%} | "
                f"Excess: {summary['excess_return']:+.2%}"
            )
            st.rerun()


def _tab_data() -> None:
    st.subheader("Database status")

    if not DB_PATH.exists():
        st.warning("Database not found. Run `beatspy data refresh` first.")
        return

    with get_db() as conn:
        summary = table_summary(conn)
        ld = latest_date(conn)

    st.metric("Database size", f"{DB_PATH.stat().st_size / 1024 / 1024:.1f} MB")
    st.metric("Latest price date", ld or "(none)")

    rows = [{"Table": t, "Rows": f"{c:,}"} for t, c in summary.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def _tab_compare() -> None:
    st.subheader("Compare strategies")
    strategies = _load_strategies()
    if len(strategies) < 2:
        st.info("Need at least 2 strategies to compare. Run more backtests!")
        return

    options = {
        f"{row['name']} ({row['strategy_id'][:8]})": row["strategy_id"]
        for _, row in strategies.iterrows()
    }
    selected = st.multiselect("Select strategies to compare", list(options.keys()), max_selections=5)
    if len(selected) < 2:
        return

    chart_data = pd.DataFrame()
    for label in selected:
        sid = options[label]
        values = _load_portfolio_values(sid)
        if not values.empty:
            chart_data[label] = values["portfolio_value"]

    # Add benchmark from first strategy
    first_sid = options[selected[0]]
    first_values = _load_portfolio_values(first_sid)
    if not first_values.empty:
        chart_data["SPY Benchmark"] = first_values["benchmark_value"]

    if not chart_data.empty:
        st.line_chart(chart_data)


def main() -> None:
    st.set_page_config(page_title="beatspy", layout="wide")
    st.title("beatspy")
    st.caption("Stock selection strategy backtesting platform. Not financial advice.")

    init_db()

    tab_dash, tab_bt, tab_compare, tab_data = st.tabs(
        ["Dashboard", "Backtest", "Compare", "Data"]
    )

    with tab_dash:
        _tab_dashboard()
    with tab_bt:
        _tab_backtest()
    with tab_compare:
        _tab_compare()
    with tab_data:
        _tab_data()


if __name__ == "__main__":
    main()
