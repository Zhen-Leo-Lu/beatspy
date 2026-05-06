"""Data completeness tests: verify DB coverage and feature computation."""

from __future__ import annotations

import sqlite3
from datetime import date

import pytest

from beatspy.config import DB_PATH
from beatspy.data.db import get_db, init_db


@pytest.fixture(scope="module")
def conn():
    """Shared read-only connection for all tests in this module."""
    if not DB_PATH.exists():
        pytest.skip("No database found — run `beatspy data refresh` first")
    init_db()
    c = sqlite3.connect(str(DB_PATH))
    c.row_factory = sqlite3.Row
    yield c
    c.close()


class TestUniverse:
    def test_has_tickers(self, conn):
        count = conn.execute("SELECT COUNT(DISTINCT ticker) FROM universe").fetchone()[0]
        assert count >= 490, f"Expected ~500 tickers in universe, got {count}"

    def test_has_sectors(self, conn):
        no_sector = conn.execute(
            "SELECT COUNT(*) FROM universe WHERE sector IS NULL OR sector = ''"
        ).fetchone()[0]
        assert no_sector == 0, f"{no_sector} tickers missing sector data"


class TestPrices:
    def test_ticker_coverage(self, conn):
        universe = conn.execute("SELECT COUNT(DISTINCT ticker) FROM universe").fetchone()[0]
        with_prices = conn.execute("SELECT COUNT(DISTINCT ticker) FROM prices").fetchone()[0]
        pct = with_prices / universe * 100
        assert pct >= 95, f"Only {pct:.1f}% of universe has price data ({with_prices}/{universe})"

    def test_min_history_depth(self, conn):
        """Each ticker should have at least 200 trading days (~10 months)."""
        shallow = conn.execute(
            "SELECT ticker, COUNT(*) as cnt FROM prices GROUP BY ticker HAVING cnt < 200"
        ).fetchall()
        # Allow a few tickers to be shallow (recently added to index)
        assert len(shallow) <= 15, (
            f"{len(shallow)} tickers have < 200 price days: "
            f"{[r['ticker'] for r in shallow[:10]]}"
        )

    def test_no_null_close(self, conn):
        nulls = conn.execute("SELECT COUNT(*) FROM prices WHERE close IS NULL").fetchone()[0]
        assert nulls == 0, f"{nulls} rows with NULL close price"

    def test_recent_data(self, conn):
        latest = conn.execute("SELECT MAX(date) FROM prices").fetchone()[0]
        assert latest is not None, "No price data at all"
        latest_date = date.fromisoformat(latest)
        age_days = (date.today() - latest_date).days
        assert age_days <= 5, f"Latest price is {age_days} days old ({latest})"


class TestFinancials:
    def test_ticker_coverage(self, conn):
        universe = conn.execute("SELECT COUNT(DISTINCT ticker) FROM universe").fetchone()[0]
        with_fin = conn.execute("SELECT COUNT(DISTINCT ticker) FROM financials").fetchone()[0]
        pct = with_fin / universe * 100
        assert pct >= 90, f"Only {pct:.1f}% of universe has financial data ({with_fin}/{universe})"

    def test_has_revenue(self, conn):
        """Most tickers should have TotalRevenue."""
        with_rev = conn.execute(
            "SELECT COUNT(DISTINCT ticker) FROM financials WHERE metric = 'TotalRevenue'"
        ).fetchone()[0]
        assert with_rev >= 450, f"Only {with_rev} tickers have TotalRevenue"

    def test_has_eps(self, conn):
        with_eps = conn.execute(
            "SELECT COUNT(DISTINCT ticker) FROM financials WHERE metric IN ('DilutedEPS', 'BasicEPS')"
        ).fetchone()[0]
        assert with_eps >= 450, f"Only {with_eps} tickers have EPS data"

    def test_quarters_per_ticker(self, conn):
        """Each ticker with financials should have at least 3 quarters of revenue."""
        shallow = conn.execute(
            "SELECT ticker, COUNT(DISTINCT period_end) as q FROM financials "
            "WHERE metric = 'TotalRevenue' GROUP BY ticker HAVING q < 3"
        ).fetchall()
        assert len(shallow) <= 20, (
            f"{len(shallow)} tickers have < 3 quarters of revenue"
        )


class TestFeatureCompleteness:
    """Test that features compute successfully for the current data."""

    @pytest.fixture(scope="class")
    def feature_df(self, conn):
        from beatspy.features.registry import compute_all

        tickers = [r[0] for r in conn.execute(
            "SELECT DISTINCT ticker FROM universe ORDER BY ticker LIMIT 50"
        ).fetchall()]
        return compute_all(tickers, date(2026, 3, 1), conn)

    def test_momentum_coverage(self, feature_df):
        pct = feature_df["momentum"].notna().mean()
        assert pct >= 0.90, f"Momentum coverage: {pct:.0%}"

    def test_growth_coverage(self, feature_df):
        pct = feature_df["growth"].notna().mean()
        assert pct >= 0.80, f"Growth coverage: {pct:.0%}"

    def test_quality_coverage(self, feature_df):
        pct = feature_df["quality"].notna().mean()
        assert pct >= 0.85, f"Quality coverage: {pct:.0%}"

    def test_valuation_coverage(self, feature_df):
        pct = feature_df["valuation"].notna().mean()
        assert pct >= 0.80, f"Valuation coverage: {pct:.0%}"

    def test_risk_coverage(self, feature_df):
        pct = feature_df["risk"].notna().mean()
        assert pct >= 0.90, f"Risk coverage: {pct:.0%}"

    def test_momentum_range(self, feature_df):
        """Momentum should be a reasonable return (not 10000%)."""
        m = feature_df["momentum"].dropna()
        assert m.min() > -0.99, f"Momentum min: {m.min()}"
        assert m.max() < 5.0, f"Momentum max: {m.max()}"

    def test_quality_range(self, feature_df):
        q = feature_df["quality"].dropna()
        assert q.min() >= 0.0, f"Quality min: {q.min()}"
        assert q.max() <= 1.0, f"Quality max: {q.max()}"

    def test_risk_positive(self, feature_df):
        r = feature_df["risk"].dropna()
        assert (r >= 0).all(), "Risk should be non-negative (annualized volatility)"

    def test_valuation_positive(self, feature_df):
        v = feature_df["valuation"].dropna()
        assert (v > 0).all(), "Valuation (earnings yield) should be positive"
