"""Quality: gross margin (gross_profit / revenue); fallback: FCF > 0."""

from __future__ import annotations

import sqlite3
from datetime import date

from beatspy.config import FINANCIALS_LAG_DAYS
from beatspy.data.financials import get_metric
from beatspy.features.base import Feature


class QualityFeature(Feature):
    name = "quality"
    higher_is_better = True

    def compute(
        self,
        ticker: str,
        as_of_date: date,
        conn: sqlite3.Connection,
    ) -> float | None:
        margin = self._gross_margin(ticker, as_of_date, conn)
        if margin is not None:
            return margin
        return self._fcf_positive(ticker, as_of_date, conn)

    def _gross_margin(
        self,
        ticker: str,
        as_of_date: date,
        conn: sqlite3.Connection,
    ) -> float | None:
        gp = get_metric(ticker, "GrossProfit", as_of_date.isoformat(), FINANCIALS_LAG_DAYS, conn=conn)
        rev = get_metric(ticker, "TotalRevenue", as_of_date.isoformat(), FINANCIALS_LAG_DAYS, conn=conn)
        if gp.empty or rev.empty:
            return None
        gross = gp.iloc[0]["value"]
        revenue = rev.iloc[0]["value"]
        if gross is None or revenue is None or revenue == 0:
            return None
        return max(0.0, min(1.0, gross / revenue))

    def _fcf_positive(
        self,
        ticker: str,
        as_of_date: date,
        conn: sqlite3.Connection,
    ) -> float | None:
        df = get_metric(ticker, "FreeCashFlow", as_of_date.isoformat(), FINANCIALS_LAG_DAYS, conn=conn)
        if df.empty:
            return None
        val = df.iloc[0]["value"]
        if val is None:
            return None
        return 1.0 if val > 0 else 0.0
