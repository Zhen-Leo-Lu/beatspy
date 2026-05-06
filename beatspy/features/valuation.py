"""Valuation: earnings yield (1/PE) computed from price and EPS in DB."""

from __future__ import annotations

import sqlite3
from datetime import date

from beatspy.config import FINANCIALS_LAG_DAYS
from beatspy.data.financials import get_metric
from beatspy.data.prices import get_close_series
from beatspy.features.base import Feature


class ValuationFeature(Feature):
    name = "valuation"
    higher_is_better = True

    def compute(
        self,
        ticker: str,
        as_of_date: date,
        conn: sqlite3.Connection,
    ) -> float | None:
        close = get_close_series(ticker, as_of_date.isoformat(), 1, conn=conn)
        if close.empty:
            return None
        price = float(close.iloc[-1])
        if price <= 0:
            return None

        # Trailing 4-quarter EPS
        for metric in ("DilutedEPS", "BasicEPS"):
            eps = self._trailing_eps(ticker, metric, as_of_date, conn)
            if eps is not None and eps > 0:
                return eps / price  # earnings yield
        return None

    def _trailing_eps(
        self,
        ticker: str,
        metric: str,
        as_of_date: date,
        conn: sqlite3.Connection,
    ) -> float | None:
        """Sum the 4 most recent quarters of EPS."""
        df = get_metric(ticker, metric, as_of_date.isoformat(), FINANCIALS_LAG_DAYS, conn=conn)
        if len(df) < 4:
            return None
        total = 0.0
        for i in range(4):
            v = df.iloc[i]["value"]
            if v is None:
                return None
            total += v
        return total
