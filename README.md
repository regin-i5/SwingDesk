# NSE Swing Desk — 2-Stage Nifty 100 Automated Trendline Scanner

Zero-cost, automated 2-stage NIFTY 100 swing-trade scanner & mobile-first dark-mode PWA hosted on GitHub Pages / Cloudflare Pages with daily weekday updates at **4:15 PM IST** via GitHub Actions.

## Architecture

1. **Universe (`data/nifty100.json` & `config.json`)**
   - Static NSE NIFTY 100 constituent list with `.NS` suffixes (immune to NSE website bot-blocking in CI).
   - `config.json` controls `capital_inr` (₹10,000), `max_net_risk_inr` (₹500), `broker` (`Zerodha` / `Upstox`), `max_ai_candidates` (`6`), optional `pinned_watchlist`, and optional manual `optional_levels`.

2. **Stage 1: Quant & Multi-Timeframe Trendline Engine (`scripts/trendline_scanner.py`)**
   - Batch-downloads 5 years of daily OHLCV via `yfinance`.
   - Computes `20 EMA`, `50 SMA`, `200 SMA`, Wilder `RSI(14)`, Wilder `ATR(14)`, and `Volume / 20D Avg Volume`, plus resamples into Weekly (`W-FRI`) and Monthly (`ME`) bars.
   - Uses `scipy.signal.argrelextrema` to fit non-body-cutting **Monthly (Red)**, **Weekly (Purple)**, and **Daily (Blue)** trendlines, projects each line to today, and flags `BREAKOUT`, `RETEST`, and `SUPPORT_BOUNCE` setups.
   - Scores (`0–100`) and shortlists only the top `max_ai_candidates` (default `6`) + `pinned_watchlist`.

3. **Stage 2: Chart Generation + Gemini 4 Hydrogen Visual Audit (`scripts/update_signals.py`)**
   - Renders `#0F172A` dark-mode 180-bar candlestick charts with volume, 20 EMA, 50 SMA, and Red/Purple/Blue trendlines to `docs/charts/{SYMBOL}.png` via `mplfinance`.
   - Computes deterministic Two-Tranche, Single-Shot Dip, and Pure Breakout sizing, exact Zerodha/Upstox charges, and GTT Trigger/Limit prices strictly capped to `max_net_risk_inr`.
   - Sends each chart PNG + JSON metrics to `gemini-4-hydrogen` (with `8s` Free Tier pacing + exponential backoff) for visual trendline audit, sorting `READY NOW` setups first into `docs/data/swing_plan.json`.

4. **Mobile PWA Frontend (`docs/index.html`)**
   - Displays the **Nifty 100 Scan Summary** strip (`Scanned`, `Ready Now`, `Last Updated`), quick filter pills (`All Shortlisted` | `Ready Now Only`), tap-to-zoom 180D trendline chart viewer, vertical Price Ladder, GTT Quick-Punch copy cards, and live editable Capital/Risk/Broker simulation.

## Local Development

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run unit tests
python scripts/test_quant.py -v

# Run full 2-stage pipeline (requires GEMINI_API_KEY in env or .env)
python scripts/update_signals.py

# Or test offline without calling Gemini
python scripts/update_signals.py --skip-ai

# Serve locally
python3 -m http.server -d docs 8080
```
