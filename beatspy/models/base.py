"""Abstract base class for scoring models."""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class ScoringModel(ABC):
    """A model takes raw features (tickers × features) and returns scored/ranked tickers."""

    name: str

    @abstractmethod
    def score(self, raw_features: pd.DataFrame) -> pd.DataFrame:
        """Given raw features, return DataFrame with at least 'score' and 'rank' columns,
        plus any intermediate columns (percentile ranks, etc.), sorted by score descending."""

    @abstractmethod
    def config_dict(self) -> dict:
        """Return the model configuration as a JSON-serializable dict."""
