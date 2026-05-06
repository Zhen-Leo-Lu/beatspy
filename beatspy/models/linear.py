"""Linear weighted percentile scoring model (plan §3.2)."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from beatspy.config import W_GROWTH, W_MOMENTUM, W_QUALITY, W_RISK, W_VALUATION
from beatspy.models.base import ScoringModel

logger = logging.getLogger(__name__)

POSITIVE_FACTORS = ["momentum", "growth", "quality", "valuation"]


class LinearModel(ScoringModel):
    name = "linear_v1"

    def __init__(
        self,
        weights: dict[str, float] | None = None,
    ) -> None:
        self.weights = weights or {
            "momentum": W_MOMENTUM,
            "growth": W_GROWTH,
            "valuation": W_VALUATION,
            "quality": W_QUALITY,
            "risk": W_RISK,
        }

    def score(self, raw_features: pd.DataFrame) -> pd.DataFrame:
        df = raw_features.copy()
        feature_names = list(self.weights.keys())

        for c in feature_names:
            if c not in df.columns:
                df[c] = np.nan

        # Log and impute missing values
        for c in feature_names:
            n_missing = int(df[c].isna().sum())
            if n_missing > 0:
                logger.info(
                    "Missing %s: %d/%d (%.0f%%)",
                    c, n_missing, len(df), 100 * n_missing / len(df),
                )
            med = df[c].median()
            if pd.isna(med):
                med = 0.0
            df[c] = df[c].fillna(med)

        # Percentile rank
        pct = pd.DataFrame(index=df.index)
        for c in feature_names:
            pct[c] = df[c].rank(method="average", pct=True)

        for c in feature_names:
            df[f"pct_{c}"] = pct[c]

        # Weighted score: positive factors add, risk subtracts
        s = pd.Series(0.0, index=df.index)
        for c, w in self.weights.items():
            if c == "risk":
                s -= w * pct[c]
            else:
                s += w * pct[c]
        df["score"] = s

        df = df.sort_values("score", ascending=False)
        df["rank"] = range(1, len(df) + 1)
        return df

    def config_dict(self) -> dict:
        return {"name": self.name, "weights": self.weights}
