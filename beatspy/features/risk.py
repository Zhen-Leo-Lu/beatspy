"""Risk: annualized volatility of daily returns."""

from __future__ import annotations

import sqlite3
from datetime import date

import numpy as np

from beatspy.config import RISK_TRADING_DAYS
from beatspy.data.prices import get_close_series
from beatspy.features.base import Feature


class RiskFeature(Feature):
    name = "risk"
    higher_is_better = False

    def compute(
        self,
        ticker: str,
        as_of_date: date,
        conn: sqlite3.Connection,
    ) -> float | None:
        close = get_close_series(ticker, as_of_date.isoformat(), RISK_TRADING_DAYS + 5, conn=conn)
        if len(close) < 10:
            return None
        rets = close.pct_change().dropna().iloc[-RISK_TRADING_DAYS:]
        if len(rets) < 10:
            return None
        return float(rets.std() * np.sqrt(252))
