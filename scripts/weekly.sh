#!/usr/bin/env bash
# Weekly data refresh. Use from cron or manually.
# Example cron: 0 6 * * 1 cd /path/to/beatspy && ./scripts/weekly.sh >> logs/weekly.log 2>&1
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
if [[ -f .venv/bin/activate ]]; then
  # shellcheck source=/dev/null
  source .venv/bin/activate
fi
beatspy data refresh
