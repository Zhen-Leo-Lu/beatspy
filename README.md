# beatspy

**AI-assisted S&P 500 screening** — ranks constituents with momentum, growth, valuation, quality, risk, and news sentiment, then blends them into a single score. Optional **local LLM** narratives via [Ollama](https://ollama.com); without Ollama, sentiment uses **VADER** on aggregated headlines and narratives are short stubs.

**Not financial advice.** Outputs are for research and education only.

---

## What it measures

| Factor | Role | Default weight |
|--------|------|----------------|
| Momentum | ~3-month price return (skips last month) | 25% |
| Growth | Revenue YoY (EPS fallback) | 20% |
| Valuation | Earnings yield (1/PE) — cheaper = better | 15% |
| Sentiment | News-derived score in \[-1, 1\] | 15% |
| Quality | Gross margin or FCF sign | 10% |
| Risk | Annualized volatility (penalty) | 15% subtracted |

Signals are **percentile-ranked** within each run, then combined linearly. Weights and lookbacks live in [`beatspy/config.py`](beatspy/config.py); design rationale and tuning notes are in [`plan.md`](plan.md).

**Momentum** skips the most recent 21 trading days (~1 month) to avoid short-term reversal noise — a well-documented improvement from academic momentum research.

**Data sources:** S&P 500 list from Wikipedia; prices and fundamentals via **yfinance** (Yahoo Finance); news/sentiment pipeline in [`beatspy/sentiment.py`](beatspy/sentiment.py).

---

## Requirements

- **Python** 3.10+ (3.11 matches CI)
- Network access for Wikipedia, Yahoo Finance, and news fetches
- **Optional:** [Ollama](https://ollama.com) for LLM sentiment and richer ticker narratives

---

## Install

```bash
cd beatspy
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e ".[dev]"
```

After install you can use either:

- `python -m beatspy …`
- `beatspy …` (console script from [`pyproject.toml`](pyproject.toml))

---

## Optional: Ollama

1. Install and start Ollama (default API: `http://127.0.0.1:11434`).
2. Pull a model, e.g. `ollama pull llama3.2`, or set `OLLAMA_MODEL` to a tag you already use.
3. Copy [`.env.example`](.env.example) to `.env` and set `OLLAMA_BASE_URL` / `OLLAMA_MODEL` if needed.

If Ollama is not running, the pipeline still runs: **VADER** for sentiment and **stub** narratives. Set `OLLAMA_DISABLED=1` to skip the Ollama health check and always use those fallbacks.

The Ollama probe now uses a **60-second TTL**, so if you start Ollama after the pipeline begins, it will be detected on the next check.

---

## CLI usage

Refresh or inspect the universe (writes [`data/sp500.csv`](data/sp500.csv) on `--refresh`):

```bash
python -m beatspy universe --refresh    # download latest S&P 500 from Wikipedia
python -m beatspy universe --list       # print tickers from saved CSV
```

Full scoring run (~503 names; can be slow due to Yahoo rate limits; Ollama adds time if enabled):

```bash
python -m beatspy run -o data/last_run.json
```

Fast dev / smoke test:

```bash
python -m beatspy run --limit 30 --no-narratives -o data/last_run.json
```

| Flag | Meaning |
|------|--------|
| `--limit N` | Only first *N* tickers from the universe file |
| `--top` | Primary list size (default **10**) |
| `--watch` | Watchlist depth (default **20**; includes primary) |
| `--refresh-universe` | Refresh Wikipedia list before scoring |
| `--no-narratives` | Skip LLM explanation block |
| `--no-cache` | Ignore cached signals; always re-fetch from Yahoo |
| `--no-print` | Write JSON only; no stdout |
| `-o`, `--output` | Report path (default `data/last_run.json`) |
| `-v`, `--verbose` | Verbose logging |

JSON output includes `meta` (run timestamp, data quality), `top_primary`, `watchlist_top`, and `narratives`.

---

## Signal caching

Raw signals are saved to `data/signals_cache.parquet` after each fetch. Subsequent runs within the cache TTL (default **6 hours**) reuse the cached data, making it fast to iterate on scoring weights without re-fetching 500+ tickers. Use `--no-cache` to force a fresh fetch.

---

## Tests

```bash
pip install -e ".[dev]"
pytest
```

Tests cover the scoring formula, signal helper functions, and JSON parsing — no network calls required.

---

## Web UI (Streamlit)

Loads **`data/last_run.json`** by default. **Results** shows top picks with a score bar chart, data quality metadata, and narrative expanders; **Factors** explains the model. Sidebar: **run a new analysis**, toggle signal cache, or **Advanced → upload** JSON to preview without overwriting.

```bash
cd beatspy
source .venv/bin/activate
streamlit run beatspy/streamlit_app.py
```

Opens at `http://localhost:8501` by default.

---

## Automation

| Method | Behavior |
|--------|----------|
| **GitHub Actions** | [`.github/workflows/weekly.yml`](.github/workflows/weekly.yml) — Mondays **14:00 UTC** and manual `workflow_dispatch`. Sets `OLLAMA_DISABLED=1` so CI uses VADER + stubs unless you add an Ollama step. Uploads `data/last_run.json` as an artifact. |
| **Local cron** | [`scripts/weekly.sh`](scripts/weekly.sh) refreshes the universe and runs the pipeline. Example: `0 6 * * 1 cd /path/to/beatspy && ./scripts/weekly.sh >> logs/weekly.log 2>&1` |

---

## Project layout

| Path | Role |
|------|------|
| `beatspy/config.py` | Weights, lookbacks, paths |
| `beatspy/universe.py` | S&P 500 fetch + CSV |
| `beatspy/signals.py` | Yahoo Finance signals (momentum, growth, quality, valuation, risk) |
| `beatspy/sentiment.py` | News + sentiment |
| `beatspy/llm_local.py` | Ollama HTTP client (TTL probe) |
| `beatspy/scoring.py` | Percentiles + weighted score |
| `beatspy/narrative.py` | Optional LLM explanations |
| `beatspy/pipeline.py` | Orchestration, caching, JSON report |
| `beatspy/streamlit_app.py` | Streamlit UI |
| `tests/` | Unit tests (pytest) |
| `data/sp500.csv` | Cached universe (generated) |
| `data/last_run.json` | Last report (generated) |
| `data/signals_cache.parquet` | Cached signals (generated) |
