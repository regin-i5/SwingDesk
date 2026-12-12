# NSE Swing Trade Dashboard

Zero-cost, automated NSE Swing Trade Dashboard designed for mobile viewing, powered by deterministic Python quant calculations, `yfinance`, `gemini-4-hydrogen` (`google-genai` structured JSON output), GitHub Actions, and static hosting on GitHub Pages or Cloudflare Pages.

## Project Structure

- `config.json` — Watchlist, capital (INR), max net risk per trade (INR), broker (`Zerodha` or `Upstox`), and optional manual Monthly/Weekly/Daily S/R and level overrides.
- `scripts/update_signals.py` — Fetches 1-year daily OHLCV via `yfinance`, computes technical indicators, trade levels, risk-capped sizing across 3 execution styles, exact NSE equity delivery charges, GTT Trigger/Limit prices, and calls `gemini-4-hydrogen` for qualitative verdicts and rationale. Saves consolidated output to `docs/data/swing_plan.json` (never overwrites if Yahoo Finance errors).
- `scripts/test_quant.py` — Deterministic unit tests for charges, risk caps, GTT tick alignment, manual overrides, and Yahoo Finance failure safety.
- `docs/` — Zero-build static mobile-first dark-mode PWA (`index.html`, `manifest.json`, `icons/`, `data/swing_plan.json`).
- `.github/workflows/daily_update.yml` — Runs every weekday at 4:15 PM IST (`45 10 * * 1-5` UTC) plus manual `workflow_dispatch`, auto-committing updated `docs/data/swing_plan.json` to `main`.

## Setup & Deployment (Zero-Cost)

### 1. Configure Secrets & GitHub Pages
1. Push this repository to GitHub (default branch `main`).
2. Go to **Settings → Secrets and variables → Actions → New repository secret**:
   - Name: `GEMINI_API_KEY`
   - Value: Your Google AI Studio Gemini API key.
3. Go to **Settings → Actions → General → Workflow permissions**:
   - Select **Read and write permissions** so the workflow can commit `docs/data/swing_plan.json`.
4. Go to **Settings → Pages**:
   - Source: **Deploy from a branch**
   - Branch: `main`, Folder: `/docs`
   - *(Alternative)* Connect the repo to **Cloudflare Pages** with build output directory `docs` and no build command.

### 2. Trigger First Run & Add to Home Screen
1. Open **Actions → Daily NSE Swing Signal Update → Run workflow** to generate live signals immediately.
2. Open your GitHub Pages / Cloudflare Pages URL on your phone and tap **Share → Add to Home Screen** (iOS) or **Install App** (Android).

## Local Development

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run unit tests
python scripts/test_quant.py -v

# Run full signal update (requires GEMINI_API_KEY)
export GEMINI_API_KEY="your-api-key"
python scripts/update_signals.py

# Or preview deterministic quant without calling Gemini
python scripts/update_signals.py --skip-ai

# Serve the static PWA locally
python3 -m http.server -d docs 8000
```

## Editing Watchlist & Manual S/R Overrides

Edit `config.json` anytime:
- `watchlist`: Array of Yahoo Finance NSE symbols (e.g. `"MOTHERSON.NS"`).
- `capital_inr`: Account capital allocated per setup.
- `max_net_risk_inr`: Hard ceiling on worst-case loss **including all brokerage, STT, stamp duty, exchange/SEBI fees, GST, and DP charges**.
- `broker`: `"Zerodha"` or `"Upstox"`.
- `optional_levels`: Set any non-null override (`monthly_support`, `weekly_support`, `daily_support`, `daily_resistance`, `weekly_resistance`, `monthly_resistance`, `entry_1`, `entry_2`, `sl_1`, `sl_2`, `target_1`, `target_2`) per ticker. Leave `null` for automated deterministic calculation.
