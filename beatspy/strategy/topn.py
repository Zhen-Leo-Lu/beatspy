"""Top-N strategies: equal weight or score-weighted."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from beatspy.strategy.base import Strategy


def _mondays_between(start: date, end: date) -> list[date]:
    """All Mondays in [start, end]."""
    d = start
    while d.weekday() != 0:
        d += timedelta(days=1)
    out = []
    while d <= end:
        out.append(d)
        d += timedelta(days=7)
    return out


def _month_starts(start: date, end: date) -> list[date]:
    """First business day of each month in [start, end]."""
    out = []
    d = start.replace(day=1)
    while d <= end:
        candidate = d
        while candidate.weekday() >= 5:
            candidate += timedelta(days=1)
        if start <= candidate <= end:
            out.append(candidate)
        if d.month == 12:
            d = d.replace(year=d.year + 1, month=1)
        else:
            d = d.replace(month=d.month + 1)
    return out


class TopNEqualWeight(Strategy):
    name = "topn_equal"

    def __init__(self, top_n: int = 10, freq: str = "weekly") -> None:
        self.top_n = top_n
        self.freq = freq

    def select_portfolio(
        self,
        scored: pd.DataFrame,
        as_of_date: date,
    ) -> dict[str, float]:
        top = scored.head(self.top_n)
        weight = 1.0 / len(top) if len(top) > 0 else 0.0
        return {ticker: weight for ticker in top.index}

    def rebalance_dates(self, start: date, end: date) -> list[date]:
        if self.freq == "weekly":
            return _mondays_between(start, end)
        elif self.freq == "monthly":
            return _month_starts(start, end)
        raise ValueError(f"Unknown rebalance freq: {self.freq}")

    def config_dict(self) -> dict:
        return {"name": self.name, "top_n": self.top_n, "freq": self.freq}


class TopNScoreWeighted(Strategy):
    name = "topn_score_weighted"

    def __init__(self, top_n: int = 10, freq: str = "weekly") -> None:
        self.top_n = top_n
        self.freq = freq

    def select_portfolio(
        self,
        scored: pd.DataFrame,
        as_of_date: date,
    ) -> dict[str, float]:
        top = scored.head(self.top_n)
        if top.empty or top["score"].sum() <= 0:
            weight = 1.0 / max(len(top), 1)
            return {ticker: weight for ticker in top.index}
        total = top["score"].sum()
        return {ticker: float(top.loc[ticker, "score"] / total) for ticker in top.index}

    def rebalance_dates(self, start: date, end: date) -> list[date]:
        if self.freq == "weekly":
            return _mondays_between(start, end)
        elif self.freq == "monthly":
            return _month_starts(start, end)
        raise ValueError(f"Unknown rebalance freq: {self.freq}")

    def config_dict(self) -> dict:
        return {"name": self.name, "top_n": self.top_n, "freq": self.freq}
