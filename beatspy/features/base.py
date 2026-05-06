"""Abstract base class for all features."""

from __future__ import annotations

import sqlite3
from abc import ABC, abstractmethod
from datetime import date


class Feature(ABC):
    """A feature computes a single numeric value per ticker using data available
    on or before `as_of_date`.  The data layer (SQLite) provides all inputs."""

    name: str
    higher_is_better: bool = True
    requires_live_data: bool = False

    @abstractmethod
    def compute(
        self,
        ticker: str,
        as_of_date: date,
        conn: sqlite3.Connection,
    ) -> float | None:
        """Return the raw feature value, or None if data is insufficient."""
