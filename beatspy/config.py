"""Scoring weights, defaults, and paths (see plan.md)."""

from pathlib import Path

# Linear score weights (risk is subtracted)
W_MOMENTUM = 0.30
W_GROWTH = 0.25
W_VALUATION = 0.15
W_QUALITY = 0.15
W_RISK = 0.15

# Lookbacks (trading days)
MOMENTUM_TRADING_DAYS = 63   # ~3 months of price return
MOMENTUM_SKIP_DAYS = 21     # skip most recent month (short-term reversal zone)
RISK_TRADING_DAYS = 63

# Selection
TOP_N_PRIMARY = 10
TOP_N_WATCHLIST = 20

# Financials point-in-time lag: assume a quarterly report is public
# this many days after the period end date. S&P 500 companies
# typically file within 40 days; 45 is a reasonable buffer.
FINANCIALS_LAG_DAYS = 45

# Paths (repo root = parent of package)
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
DB_PATH = DATA_DIR / "beatspy.db"
