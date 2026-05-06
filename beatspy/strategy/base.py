"""Abstract base class for portfolio strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date

import pandas as pd


class Strategy(ABC):
    """Defines how to construct a portfolio from scored tickers."""

    name: str

    @abstractmethod
    def select_portfolio(
        self,
        scored: pd.DataFrame,
        as_of_date: date,
    ) -> dict[str, float]:
        """Given scored DataFrame (with 'score' column, index = ticker),
        return {ticker: weight} for the portfolio."""

    @abstractmethod
    def rebalance_dates(self, start: date, end: date) -> list[date]:
        """Return the dates when the portfolio should be rebalanced."""

    @abstractmethod
    def config_dict(self) -> dict:
        """Return strategy configuration as a JSON-serializable dict."""
