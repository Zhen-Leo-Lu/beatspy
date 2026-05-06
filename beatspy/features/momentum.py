"""Momentum: 3-month return, skipping the most recent month."""

from __future__ import annotations

import sqlite3
from datetime import date

from beatspy.config import MOMENTUM_SKIP_DAYS, MOMENTUM_TRADING_DAYS
from beatspy.data.prices import get_close_series
from beatspy.features.base import Feature


class MomentumFeature(Feature):
    name = "momentum"
    higher_is_better = True

    def compute(
        self,
        ticker: str,
        as_of_date: date,
        conn: sqlite3.Connection,
    ) -> float | None:
        need = MOMENTUM_TRADING_DAYS + MOMENTUM_SKIP_DAYS + 1
        close = get_close_series(ticker, as_of_date.isoformat(), need, conn=conn)
        if len(close) < need:
            return None
        recent = float(close.iloc[-(MOMENTUM_SKIP_DAYS + 1)])
        past = float(close.iloc[-(MOMENTUM_TRADING_DAYS + MOMENTUM_SKIP_DAYS + 1)])
        if past == 0:
            return None
        return (recent / past) - 1.0
