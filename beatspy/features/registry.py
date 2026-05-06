"""Feature registry: discover, instantiate, and bulk-compute features."""

from __future__ import annotations

import logging
import sqlite3
from datetime import date

import pandas as pd

from beatspy.features.base import Feature
from beatspy.features.growth import GrowthFeature
from beatspy.features.momentum import MomentumFeature
from beatspy.features.quality import QualityFeature
from beatspy.features.risk import RiskFeature
from beatspy.features.valuation import ValuationFeature

logger = logging.getLogger(__name__)

DEFAULT_FEATURES: list[Feature] = [
    MomentumFeature(),
    GrowthFeature(),
    QualityFeature(),
    ValuationFeature(),
    RiskFeature(),
]


def get_feature(name: str) -> Feature:
    for f in DEFAULT_FEATURES:
        if f.name == name:
            return f
    raise KeyError(f"Unknown feature: {name}")


def compute_all(
    tickers: list[str],
    as_of_date: date,
    conn: sqlite3.Connection,
    features: list[Feature] | None = None,
    backtestable_only: bool = False,
) -> pd.DataFrame:
    """Compute all features for all tickers. Returns DataFrame (tickers × features)."""
    feat_list = features or DEFAULT_FEATURES
    if backtestable_only:
        feat_list = [f for f in feat_list if not f.requires_live_data]

    data: dict[str, dict[str, float | None]] = {}
    total = len(tickers)

    for idx, ticker in enumerate(tickers):
        row: dict[str, float | None] = {}
        for f in feat_list:
            try:
                row[f.name] = f.compute(ticker, as_of_date, conn)
            except Exception as e:
                logger.warning("Feature %s failed for %s: %s", f.name, ticker, e)
                row[f.name] = None
        data[ticker] = row
        if (idx + 1) % 50 == 0 or (idx + 1) == total:
            logger.info("Features progress: %d/%d", idx + 1, total)

    df = pd.DataFrame.from_dict(data, orient="index")
    df.index.name = "ticker"
    return df
