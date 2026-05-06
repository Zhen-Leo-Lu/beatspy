"""Growth: YoY revenue growth (same quarter, 4 quarters back); EPS fallback."""

from __future__ import annotations

import sqlite3
from datetime import date

from beatspy.config import FINANCIALS_LAG_DAYS
from beatspy.data.financials import get_metric
from beatspy.features.base import Feature


class GrowthFeature(Feature):
    name = "growth"
    higher_is_better = True

    def compute(
        self,
        ticker: str,
        as_of_date: date,
        conn: sqlite3.Connection,
    ) -> float | None:
        for metric in ("TotalRevenue", "DilutedEPS", "BasicEPS"):
            g = self._yoy(ticker, metric, as_of_date, conn)
            if g is not None:
                return g
        return None

    def _yoy(
        self,
        ticker: str,
        metric: str,
        as_of_date: date,
        conn: sqlite3.Connection,
    ) -> float | None:
        df = get_metric(ticker, metric, as_of_date.isoformat(), FINANCIALS_LAG_DAYS, conn=conn)
        if len(df) < 2:
            return None

        # Match by quarter: find latest quarter and the same quarter one year prior
        latest_val = df.iloc[0]["value"]
        latest_end = df.iloc[0]["period_end"]
        if latest_val is None:
            return None

        latest_month = int(latest_end[5:7])
        for i in range(1, len(df)):
            row_end = df.iloc[i]["period_end"]
            row_month = int(row_end[5:7])
            row_year = int(row_end[:4])
            latest_year = int(latest_end[:4])
            if row_month == latest_month and latest_year - row_year == 1:
                yago_val = df.iloc[i]["value"]
                if yago_val is not None and yago_val != 0:
                    return (latest_val / yago_val) - 1.0

        # Fallback: if we have 4+ rows, compare latest vs 3 quarters back
        # (approximate YoY, off by one quarter)
        if len(df) >= 4:
            yago_val = df.iloc[3]["value"]
            if yago_val is not None and yago_val != 0:
                return (latest_val / yago_val) - 1.0

        return None
