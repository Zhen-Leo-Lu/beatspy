"""Performance metrics: Sharpe, drawdown, turnover, etc."""

from __future__ import annotations

import numpy as np
import pandas as pd


def total_return(values: pd.Series) -> float:
    if len(values) < 2:
        return 0.0
    return float(values.iloc[-1] / values.iloc[0]) - 1.0


def annualized_return(values: pd.Series) -> float:
    tr = total_return(values)
    days = (values.index[-1] - values.index[0]).days if len(values) >= 2 else 0
    if days <= 0:
        return 0.0
    return float((1 + tr) ** (365.0 / days) - 1)


def max_drawdown(values: pd.Series) -> float:
    if len(values) < 2:
        return 0.0
    cummax = values.cummax()
    drawdown = (values - cummax) / cummax
    return float(drawdown.min())


def sharpe_ratio(portfolio: pd.Series, benchmark: pd.Series) -> float:
    """Annualized Sharpe based on daily excess returns."""
    if len(portfolio) < 2 or len(benchmark) < 2:
        return 0.0
    port_ret = portfolio.pct_change().dropna()
    bench_ret = benchmark.pct_change().dropna()
    common = port_ret.index.intersection(bench_ret.index)
    if len(common) < 2:
        return 0.0
    excess = port_ret.loc[common] - bench_ret.loc[common]
    if excess.std() == 0:
        return 0.0
    return float(excess.mean() / excess.std() * np.sqrt(252))


def turnover(portfolios: list[dict[str, float]]) -> float:
    """Average turnover across consecutive rebalances.

    Turnover = fraction of portfolio that changed.
    """
    if len(portfolios) < 2:
        return 0.0
    turnovers = []
    for i in range(1, len(portfolios)):
        prev = set(portfolios[i - 1].keys())
        curr = set(portfolios[i].keys())
        changed = len(prev.symmetric_difference(curr))
        total = len(prev.union(curr))
        turnovers.append(changed / total if total > 0 else 0.0)
    return float(np.mean(turnovers))


def hit_rate(
    portfolio_values: pd.Series,
    benchmark_values: pd.Series,
    rebalance_dates: list,
) -> float:
    """Fraction of rebalance periods where portfolio beat benchmark."""
    if len(rebalance_dates) < 2:
        return 0.0
    wins = 0
    total = 0
    for i in range(1, len(rebalance_dates)):
        d0 = pd.Timestamp(rebalance_dates[i - 1])
        d1 = pd.Timestamp(rebalance_dates[i])
        p_mask = (portfolio_values.index >= d0) & (portfolio_values.index <= d1)
        b_mask = (benchmark_values.index >= d0) & (benchmark_values.index <= d1)
        pv = portfolio_values.loc[p_mask]
        bv = benchmark_values.loc[b_mask]
        if len(pv) < 2 or len(bv) < 2:
            continue
        p_ret = float(pv.iloc[-1] / pv.iloc[0]) - 1.0
        b_ret = float(bv.iloc[-1] / bv.iloc[0]) - 1.0
        total += 1
        if p_ret > b_ret:
            wins += 1
    return wins / total if total > 0 else 0.0


def compute_summary(
    portfolio_values: pd.Series,
    benchmark_values: pd.Series,
    rebalance_dates: list | None = None,
    portfolios_list: list[dict[str, float]] | None = None,
) -> dict[str, float]:
    """Compute all metrics and return as a dict."""
    out = {
        "total_return": total_return(portfolio_values),
        "annualized_return": annualized_return(portfolio_values),
        "benchmark_total_return": total_return(benchmark_values),
        "benchmark_annualized_return": annualized_return(benchmark_values),
        "excess_return": total_return(portfolio_values) - total_return(benchmark_values),
        "sharpe_ratio": sharpe_ratio(portfolio_values, benchmark_values),
        "max_drawdown": max_drawdown(portfolio_values),
        "benchmark_max_drawdown": max_drawdown(benchmark_values),
    }
    if rebalance_dates:
        out["hit_rate"] = hit_rate(portfolio_values, benchmark_values, rebalance_dates)
    if portfolios_list:
        out["avg_turnover"] = turnover(portfolios_list)
    return out
