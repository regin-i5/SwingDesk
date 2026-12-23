#!/usr/bin/env python3
"""Stage 1: Nifty 100 Multi-Timeframe Trendline Scanner & Quant Sizing Engine.

Downloads 5 years of daily OHLCV via yfinance for Nifty 100 constituents (plus any
pinned_watchlist tickers), resamples to Weekly (W-FRI) and Monthly (ME) bars,
detects non-body-cutting support & resistance trendlines via scipy.signal.argrelextrema,
flags BREAKOUT / RETEST / SUPPORT_BOUNCE setups, computes risk-capped position sizing
and Indian equity delivery charges (Zerodha & Upstox), and shortlists top candidates.
"""

from __future__ import annotations

import json
import math
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.signal import argrelextrema

IST = ZoneInfo("Asia/Kolkata")
ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT_DIR / "config.json"
DEFAULT_NIFTY100_PATH = ROOT_DIR / "data" / "nifty100.json"
DEFAULT_TRENDLINES_STATE_PATH = ROOT_DIR / "docs" / "data" / "trendlines_state.json"

MARKET_CLOSE_HOUR_IST = 15
MARKET_CLOSE_MINUTE_IST = 35
LOCK_HYSTERESIS_POINTS = 3.5
LOCK_HYSTERESIS_PCT = 0.15
CONTINUITY_BONUS_POINTS = 2.0

NSE_TICK_SIZE = 0.05

BROKER_FEE_CONFIG: dict[str, dict[str, float]] = {
    "Zerodha": {
        "brokerage_per_order": 0.0,
        "dp_per_sell_day": 15.34,
    },
    "Upstox": {
        "brokerage_per_order": 20.0,
        "dp_per_sell_day": 23.60,
    },
}


class YahooFinanceFetchError(RuntimeError):
    """Raised when Yahoo Finance returns an error or unusable OHLCV data."""


def round_tick(price: float, tick: float = NSE_TICK_SIZE) -> float:
    """Round a price to the nearest NSE tick (₹0.05)."""
    return round(round(price / tick) * tick, 2)


def normalize_broker(broker: str) -> str:
    """Normalize and validate broker name."""
    cleaned = broker.strip().lower()
    if cleaned == "zerodha":
        return "Zerodha"
    if cleaned == "upstox":
        return "Upstox"
    raise ValueError(f"Unsupported broker '{broker}'. Expected 'Zerodha' or 'Upstox'.")


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load and validate config.json."""
    with config_path.open("r", encoding="utf-8") as fh:
        cfg = json.load(fh)

    capital_inr = float(cfg.get("capital_inr", 13300))
    max_net_risk_inr = float(cfg.get("max_net_risk_inr", 500))
    if capital_inr <= 0 or max_net_risk_inr <= 0:
        raise ValueError("config.json 'capital_inr' and 'max_net_risk_inr' must be positive.")

    broker = normalize_broker(str(cfg.get("broker", "Zerodha")))
    max_ai_candidates = max(1, int(cfg.get("max_ai_candidates", 6)))

    pinned_raw = cfg.get("pinned_watchlist", cfg.get("watchlist", []))
    pinned_watchlist = [
        str(t).strip() for t in (pinned_raw if isinstance(pinned_raw, list) else []) if str(t).strip()
    ]
    # Only honor pinned_watchlist if explicitly configured as pinned_watchlist
    if "pinned_watchlist" not in cfg:
        pinned_watchlist = []

    optional_levels = cfg.get("optional_levels", {})
    if not isinstance(optional_levels, dict):
        optional_levels = {}

    return {
        "capital_inr": capital_inr,
        "max_net_risk_inr": max_net_risk_inr,
        "broker": broker,
        "max_ai_candidates": max_ai_candidates,
        "pinned_watchlist": pinned_watchlist,
        "optional_levels": optional_levels,
    }


def load_nifty100_universe(nifty100_path: Path = DEFAULT_NIFTY100_PATH) -> list[dict[str, str]]:
    """Load Nifty 100 constituents from local data/nifty100.json."""
    with nifty100_path.open("r", encoding="utf-8") as fh:
        items = json.load(fh)
    if not isinstance(items, list) or not items:
        raise ValueError(f"{nifty100_path} must contain a non-empty list of Nifty 100 tickers.")
    return items


def fetch_bulk_ohlcv(
    tickers: list[str],
    period: str = "10y",
    min_success_ratio: float = 0.70,
    max_retries: int = 3,
) -> dict[str, pd.DataFrame]:
    """Batch-download daily OHLCV for all tickers via yfinance."""
    unique_tickers = list(dict.fromkeys(tickers))
    last_err: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            raw = yf.download(
                tickers=unique_tickers,
                period=period,
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
            )
            if raw is None or raw.empty:
                raise YahooFinanceFetchError("Empty bulk OHLCV response from Yahoo Finance.")

            result: dict[str, pd.DataFrame] = {}
            if len(unique_tickers) == 1 and not isinstance(raw.columns, pd.MultiIndex):
                df = raw.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
                if len(df) >= 60:
                    result[unique_tickers[0]] = _normalize_index(df)
            else:
                top_cols = set(raw.columns.get_level_values(0)) if isinstance(raw.columns, pd.MultiIndex) else set()
                for ticker in unique_tickers:
                    if ticker not in top_cols:
                        continue
                    df = raw[ticker].dropna(subset=["Open", "High", "Low", "Close", "Volume"])
                    if len(df) < 60:
                        continue
                    last_close = float(df["Close"].iloc[-1])
                    if not math.isfinite(last_close) or last_close <= 0:
                        continue
                    result[ticker] = _normalize_index(df)

            required = max(1, int(len(unique_tickers) * min_success_ratio))
            if len(result) < required:
                raise YahooFinanceFetchError(
                    f"Only {len(result)}/{len(unique_tickers)} tickers returned valid OHLCV (need >= {required})."
                )
            return result
        except Exception as exc:
            last_err = exc
            if attempt < max_retries:
                time.sleep(2.0 * attempt)

    raise YahooFinanceFetchError(f"Yahoo Finance download failed after {max_retries} attempts: {last_err}")


def _normalize_index(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure tz-naive DatetimeIndex sorted ascending."""
    out = df.copy()
    idx = pd.to_datetime(out.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    out.index = idx
    return out.sort_index()


def _wilder_rsi(close: pd.Series, period: int = 14) -> float:
    """Compute Wilder's RSI(14) deterministically."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    if len(close) <= period:
        avg_gain = float(gain.mean())
        avg_loss = float(loss.mean())
    else:
        avg_gain = float(gain.iloc[1 : period + 1].mean())
        avg_loss = float(loss.iloc[1 : period + 1].mean())
        for i in range(period + 1, len(close)):
            avg_gain = (avg_gain * (period - 1) + float(gain.iloc[i])) / period
            avg_loss = (avg_loss * (period - 1) + float(loss.iloc[i])) / period

    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return round(100.0 - (100.0 / (1.0 + rs)), 2)


def _wilder_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> float:
    """Compute Wilder's ATR(14) deterministically."""
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    if len(tr) <= period:
        atr = float(tr.mean())
    else:
        atr = float(tr.iloc[1 : period + 1].mean())
        for i in range(period + 1, len(tr)):
            atr = (atr * (period - 1) + float(tr.iloc[i])) / period
    return round(max(atr, 0.05), 2)


def compute_indicators(df: pd.DataFrame) -> dict[str, Any]:
    """Compute deterministic daily technical indicators from OHLCV."""
    close = df["Close"].astype(float)
    open_ = df["Open"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    volume = df["Volume"].astype(float)

    last_close = round(float(close.iloc[-1]), 2)
    last_open = round(float(open_.iloc[-1]), 2)
    prev_close = round(float(close.iloc[-2]), 2) if len(close) >= 2 else last_close
    day_change = round(last_close - prev_close, 2)
    day_change_pct = round((day_change / prev_close) * 100.0, 2) if prev_close > 0 else 0.0

    tail_1y_h = high.tail(252)
    tail_1y_l = low.tail(252)
    high_52w = round(float(tail_1y_h.max()), 2)
    low_52w = round(float(tail_1y_l.min()), 2)

    ema_20 = round(float(close.ewm(span=20, adjust=False).mean().iloc[-1]), 2)
    ema_50_series = close.ewm(span=50, adjust=False).mean()
    ema_50 = round(float(ema_50_series.iloc[-1]), 2)
    ema_50_prev5 = round(float(ema_50_series.iloc[-5] if len(ema_50_series) >= 5 else ema_50_series.iloc[0]), 2)
    ema_50_rising = bool(ema_50 >= ema_50_prev5)
    sma_50 = round(float(close.rolling(window=min(50, len(close))).mean().iloc[-1]), 2)
    sma_200 = round(float(close.rolling(window=200).mean().iloc[-1]), 2) if len(close) >= 200 else None
    ref_10d = float(close.iloc[-11]) if len(close) >= 11 else float(close.iloc[0])
    return_10d_pct = round(((last_close / ref_10d) - 1.0) * 100.0, 2) if ref_10d > 0 else 0.0

    rsi_14 = _wilder_rsi(close, period=14)
    atr_14 = _wilder_atr(high, low, close, period=14)
    atr_pct = round((atr_14 / last_close) * 100.0, 2) if last_close > 0 else 0.0

    today_volume = int(round(float(volume.iloc[-1])))
    if len(volume) >= 21:
        avg_vol_20d = float(volume.iloc[-21:-1].mean())
    elif len(volume) > 1:
        avg_vol_20d = float(volume.iloc[:-1].mean())
    else:
        avg_vol_20d = float(today_volume)
    avg_vol_20d_int = int(round(avg_vol_20d))
    vol_ratio = round(today_volume / avg_vol_20d, 2) if avg_vol_20d > 0 else 1.0

    last_idx = df.index[-1]
    candle_date = last_idx.strftime("%Y-%m-%d")

    return {
        "candle_date": candle_date,
        "last_open": last_open,
        "last_close": last_close,
        "prev_close": prev_close,
        "day_change": day_change,
        "day_change_pct": day_change_pct,
        "is_green": last_close > last_open,
        "high_52w": high_52w,
        "low_52w": low_52w,
        "ema_20": ema_20,
        "ema_50": ema_50,
        "ema_50_prev5": ema_50_prev5,
        "ema_50_rising": ema_50_rising,
        "sma_50": sma_50,
        "sma_200": sma_200,
        "return_10d_pct": return_10d_pct,
        "rsi_14": rsi_14,
        "atr_14": atr_14,
        "atr_pct": atr_pct,
        "today_volume": today_volume,
        "avg_volume_20d": avg_vol_20d_int,
        "volume_vs_20d_avg": vol_ratio,
        "swing_high_20d": round(float(high.tail(20).max()), 2),
        "swing_low_20d": round(float(low.tail(20).min()), 2),
        "swing_high_60d": round(float(high.tail(min(60, len(high))).max()), 2),
        "swing_low_60d": round(float(low.tail(min(60, len(low))).min()), 2),
    }


def _is_market_closed_ist(now_ist: datetime | None = None) -> tuple[date, bool]:
    now = (now_ist or datetime.now(IST)).astimezone(IST)
    closed = (now.hour, now.minute) >= (MARKET_CLOSE_HOUR_IST, MARKET_CLOSE_MINUTE_IST)
    return now.date(), closed


def drop_incomplete_daily_candle(
    df_daily: pd.DataFrame,
    now_ist: datetime | None = None,
    include_live: bool = False,
) -> pd.DataFrame:
    """Drop partial intraday daily bar when current IST time is before 15:35."""
    if include_live or df_daily.empty or len(df_daily) < 2:
        return df_daily
    today_date, market_closed = _is_market_closed_ist(now_ist)
    last_date = pd.Timestamp(df_daily.index[-1]).date()
    if last_date > today_date or (last_date == today_date and not market_closed):
        return df_daily.iloc[:-1]
    return df_daily


def _all_remaining_month_days_weekend(today_date: date, month_end_date: date) -> bool:
    """Return True if all remaining calendar days after today_date through month_end_date are Sat/Sun."""
    if month_end_date <= today_date:
        return False
    delta_days = (month_end_date - today_date).days
    return all((today_date + timedelta(days=offset)).weekday() >= 5 for offset in range(1, delta_days + 1))


def resample_timeframes(
    df_daily: pd.DataFrame,
    now_ist: datetime | None = None,
    include_live: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Resample closed daily OHLCV into Weekly (W-FRI) and Monthly (ME) bars, dropping unclosed trailing periods."""
    closed_daily = drop_incomplete_daily_candle(df_daily, now_ist=now_ist, include_live=include_live)
    agg = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    }
    df_weekly = closed_daily.resample("W-FRI").agg(agg).dropna(subset=["Open", "High", "Low", "Close"])
    df_monthly = closed_daily.resample("ME").agg(agg).dropna(subset=["Open", "High", "Low", "Close"])

    if not include_live:
        today_date, market_closed = _is_market_closed_ist(now_ist)
        if len(df_weekly) > 1:
            w_last_date = pd.Timestamp(df_weekly.index[-1]).date()
            if w_last_date > today_date or (w_last_date == today_date and not market_closed):
                df_weekly = df_weekly.iloc[:-1]

        if len(df_monthly) > 1:
            m_last_date = pd.Timestamp(df_monthly.index[-1]).date()
            drop_month = False
            if m_last_date > today_date:
                if not (_all_remaining_month_days_weekend(today_date, m_last_date) and market_closed):
                    drop_month = True
            elif m_last_date == today_date and not market_closed:
                drop_month = True
            if drop_month:
                df_monthly = df_monthly.iloc[:-1]

    return df_weekly, df_monthly


def _days_since(ts: pd.Timestamp, origin: pd.Timestamp) -> float:
    return (ts - origin).total_seconds() / 86400.0


def project_line_at(line: dict[str, Any], target_date: pd.Timestamp) -> float:
    """Project a fitted trendline to any target date."""
    origin = pd.Timestamp(line["origin_date"])
    dx = _days_since(target_date, origin)
    return round(float(line["slope_per_day"] * dx + line["intercept"]), 2)


def _evaluate_anchor_pair(
    dates: pd.DatetimeIndex,
    xs: np.ndarray,
    x_today: float,
    x_prev: float | None,
    highs: np.ndarray,
    lows: np.ndarray,
    body_top: np.ndarray,
    body_bot: np.ndarray,
    origin: pd.Timestamp,
    i1: int,
    i2: int,
    timeframe: str,
    kind: str,
    color: str,
    grace_bars: int,
    last_close: float,
) -> tuple[float, dict[str, Any]] | None:
    """Validate and score a single (i1, i2) trendline anchor pair against the current timeframe dataframe."""
    n_bars = len(dates)
    if i1 < 0 or i2 <= i1 or (i2 - i1) < 2 or i2 >= n_bars:
        return None
    dx = float(xs[i2] - xs[i1])
    if dx <= 0:
        return None

    ys_src = highs if kind == "resistance" else lows
    y1, y2 = float(ys_src[i1]), float(ys_src[i2])
    slope = (y2 - y1) / dx
    intercept = y1 - slope * float(xs[i1])
    y_today = slope * x_today + intercept

    if not math.isfinite(y_today) or y_today <= 0:
        return None
    ratio = y_today / last_close
    if ratio < 0.75 or ratio > 1.28:
        return None
    if kind == "support" and slope < -0.002 * last_close:
        return None
    if abs(slope) > 0.006 * last_close:
        return None

    line_vals = slope * xs[i1:] + intercept
    if np.any(line_vals <= 0):
        return None

    tol = 0.004  # 0.4% body-cut tolerance
    touch_tol = 0.012  # 1.2% touch proximity
    check_end = max(0, n_bars - grace_bars)
    span_end = max(i2 + 1, check_end)
    seg_len = span_end - i1
    seg_line = line_vals[:seg_len]

    if kind == "resistance":
        if np.any(body_top[i1:span_end] > seg_line * (1.0 + tol)):
            return None
        touches = int(np.sum(np.abs(highs[i1:] - line_vals) <= line_vals * touch_tol))
    else:
        if np.any(body_bot[i1:span_end] < seg_line * (1.0 - tol)):
            return None
        touches = int(np.sum(np.abs(lows[i1:] - line_vals) <= line_vals * touch_tol))

    span_frac = (i2 - i1) / max(1, n_bars)
    recency_frac = i2 / max(1, n_bars)
    prox_penalty = abs(y_today - last_close) / last_close

    # Reduced prox_penalty weight (18.0 -> 4.0) so structural touches/span outweigh daily close noise
    score = touches * 4.0 + span_frac * 3.0 + recency_frac * 2.5 - prox_penalty * 4.0
    dist_pct = ((last_close - y_today) / y_today) * 100.0
    y_prev_val = (slope * x_prev + intercept) if x_prev is not None else y_today

    line_dict = {
        "timeframe": timeframe,
        "kind": kind,
        "color": color,
        "origin_date": origin.strftime("%Y-%m-%d"),
        "x1_date": dates[i1].strftime("%Y-%m-%d"),
        "y1": round(y1, 2),
        "x2_date": dates[i2].strftime("%Y-%m-%d"),
        "y2": round(y2, 2),
        "slope_per_day": float(slope),
        "intercept": float(intercept),
        "y_today": round(float(y_today), 2),
        "y_prev": round(float(y_prev_val), 2),
        "touches": max(2, touches),
        "distance_pct": round(float(dist_pct), 2),
        "fit_score": round(float(score), 4),
    }
    return float(score), line_dict


def _prepare_tf_arrays(
    df_tf: pd.DataFrame,
    today_ts: pd.Timestamp,
    prev_eval_ts: pd.Timestamp | None,
) -> dict[str, Any]:
    highs = df_tf["High"].to_numpy(dtype=float)
    lows = df_tf["Low"].to_numpy(dtype=float)
    opens = df_tf["Open"].to_numpy(dtype=float)
    closes = df_tf["Close"].to_numpy(dtype=float)
    dates = df_tf.index
    origin = dates[0]
    xs = np.array([_days_since(d, origin) for d in dates], dtype=float)
    return {
        "dates": dates,
        "date_to_idx": {d.strftime("%Y-%m-%d"): idx for idx, d in enumerate(dates)},
        "origin": origin,
        "xs": xs,
        "x_today": _days_since(today_ts, origin),
        "x_prev": _days_since(prev_eval_ts, origin) if prev_eval_ts is not None else None,
        "highs": highs,
        "lows": lows,
        "body_top": np.maximum(opens, closes),
        "body_bot": np.minimum(opens, closes),
    }


def _fit_best_trendline(
    df_tf: pd.DataFrame,
    timeframe: str,
    kind: str,
    color: str,
    order: int,
    grace_bars: int,
    today_ts: pd.Timestamp,
    last_close: float,
    max_pivots: int = 12,
    prev_eval_ts: pd.Timestamp | None = None,
    _arrays: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Fit a clean non-body-cutting support or resistance line across confirmed interior argrelextrema pivots."""
    if len(df_tf) < 6:
        return None

    arr = _arrays or _prepare_tf_arrays(df_tf, today_ts, prev_eval_ts)
    n_bars = len(df_tf)

    # Strictly filter to confirmed interior bars so unconfirmed rightmost bars never repaint as pivots
    pivots: list[int] = []
    for ord_try in (order, max(1, order - 1), 1):
        if kind == "resistance":
            raw_pivots = argrelextrema(arr["highs"], np.greater_equal, order=ord_try)[0]
        else:
            raw_pivots = argrelextrema(arr["lows"], np.less_equal, order=ord_try)[0]
        confirmed = [int(p) for p in raw_pivots if ord_try <= int(p) <= (n_bars - 1 - ord_try)]
        if len(confirmed) >= 2:
            pivots = confirmed
            break

    if len(pivots) < 2:
        return None

    pivots = pivots[-max_pivots:]
    best_score = -1e9
    best_line: dict[str, Any] | None = None

    for a_idx in range(len(pivots) - 1):
        i1 = pivots[a_idx]
        for b_idx in range(a_idx + 1, len(pivots)):
            i2 = pivots[b_idx]
            evaluated = _evaluate_anchor_pair(
                dates=arr["dates"],
                xs=arr["xs"],
                x_today=arr["x_today"],
                x_prev=arr["x_prev"],
                highs=arr["highs"],
                lows=arr["lows"],
                body_top=arr["body_top"],
                body_bot=arr["body_bot"],
                origin=arr["origin"],
                i1=i1,
                i2=i2,
                timeframe=timeframe,
                kind=kind,
                color=color,
                grace_bars=grace_bars,
                last_close=last_close,
            )
            if evaluated is None:
                continue
            score, line_dict = evaluated
            if score > best_score:
                best_score = score
                best_line = line_dict

    return best_line


def load_trendlines_state(state_path: Path = DEFAULT_TRENDLINES_STATE_PATH) -> dict[str, Any]:
    """Load persisted date-only trendline anchor locks."""
    if not state_path.is_file():
        return {"locks": {}}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("locks"), dict):
            return data
    except Exception:
        pass
    return {"locks": {}}


def save_trendlines_state(
    locks: dict[str, Any],
    state_path: Path = DEFAULT_TRENDLINES_STATE_PATH,
    now_ist: datetime | None = None,
) -> None:
    """Persist date-only anchor locks atomically (never storing raw split/dividend-sensitive prices)."""
    state_path.parent.mkdir(parents=True, exist_ok=True)
    ts_str = (now_ist or datetime.now(IST)).astimezone(IST).isoformat(timespec="seconds")
    payload = {"updated_at_ist": ts_str, "locks": locks}
    tmp = state_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(state_path)


def _resolve_with_anchor_lock(
    df_tf: pd.DataFrame,
    arrays: dict[str, Any] | None,
    fresh_line: dict[str, Any] | None,
    saved_entry: dict[str, Any] | None,
    timeframe: str,
    kind: str,
    color: str,
    grace_bars: int,
    last_close: float,
    now_iso: str,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Apply date-only anchor persistence with hysteresis locking against adjusted OHLCV."""
    locked_line: dict[str, Any] | None = None
    if isinstance(saved_entry, dict) and arrays is not None and len(df_tf) >= 6:
        x1 = str(saved_entry.get("x1_date", ""))
        x2 = str(saved_entry.get("x2_date", ""))
        idx_map = arrays["date_to_idx"]
        if x1 in idx_map and x2 in idx_map:
            reconstructed = _evaluate_anchor_pair(
                dates=arrays["dates"],
                xs=arrays["xs"],
                x_today=arrays["x_today"],
                x_prev=arrays["x_prev"],
                highs=arrays["highs"],
                lows=arrays["lows"],
                body_top=arrays["body_top"],
                body_bot=arrays["body_bot"],
                origin=arrays["origin"],
                i1=idx_map[x1],
                i2=idx_map[x2],
                timeframe=timeframe,
                kind=kind,
                color=color,
                grace_bars=grace_bars,
                last_close=last_close,
            )
            if reconstructed is not None:
                locked_line = reconstructed[1]

    if locked_line is not None:
        if fresh_line is None or (
            fresh_line["x1_date"] == locked_line["x1_date"]
            and fresh_line["x2_date"] == locked_line["x2_date"]
        ):
            chosen = fresh_line if fresh_line is not None else locked_line
            return chosen, {
                "x1_date": chosen["x1_date"],
                "x2_date": chosen["x2_date"],
                "saved_score": chosen["fit_score"],
                "updated_at": now_iso,
            }

        locked_score = float(locked_line["fit_score"])
        fresh_score = float(fresh_line["fit_score"])
        required_score = max(
            locked_score + LOCK_HYSTERESIS_POINTS,
            locked_score * (1.0 + LOCK_HYSTERESIS_PCT) if locked_score > 0 else locked_score + LOCK_HYSTERESIS_POINTS,
        )
        if fresh_score >= required_score:
            return fresh_line, {
                "x1_date": fresh_line["x1_date"],
                "x2_date": fresh_line["x2_date"],
                "saved_score": fresh_line["fit_score"],
                "updated_at": now_iso,
            }
        # Hysteresis lock holds existing anchors
        return locked_line, {
            "x1_date": locked_line["x1_date"],
            "x2_date": locked_line["x2_date"],
            "saved_score": locked_line["fit_score"],
            "updated_at": str(saved_entry.get("updated_at") or now_iso),
        }

    if fresh_line is not None:
        return fresh_line, {
            "x1_date": fresh_line["x1_date"],
            "x2_date": fresh_line["x2_date"],
            "saved_score": fresh_line["fit_score"],
            "updated_at": now_iso,
        }
    return None, None


def detect_multitimeframe_trendlines(
    df_daily: pd.DataFrame,
    now_ist: datetime | None = None,
    include_live: bool = False,
    symbol_locks: dict[str, Any] | None = None,
    out_locks: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any] | None]:
    """Fit Monthly (Red), Weekly (Purple), and Daily (Blue) trendlines on closed bars projected to eval_date."""
    closed_daily = drop_incomplete_daily_candle(df_daily, now_ist=now_ist, include_live=include_live)
    df_weekly, df_monthly = resample_timeframes(closed_daily, now_ist=now_ist, include_live=include_live)
    eval_date = closed_daily.index[-1]
    prev_eval_date = closed_daily.index[-2] if len(closed_daily) >= 2 else eval_date
    last_close = float(closed_daily["Close"].iloc[-1])
    now_iso = (now_ist or datetime.now(IST)).astimezone(IST).isoformat(timespec="seconds")

    df_m = df_monthly.tail(120)   # Up to 10Y monthly
    df_w = df_weekly.tail(180)    # ~3.5Y weekly
    df_d = closed_daily.tail(252) # 1 full trading year daily

    arr_m = _prepare_tf_arrays(df_m, eval_date, prev_eval_date) if len(df_m) >= 6 else None
    arr_w = _prepare_tf_arrays(df_w, eval_date, prev_eval_date) if len(df_w) >= 6 else None
    arr_d = _prepare_tf_arrays(df_d, eval_date, prev_eval_date) if len(df_d) >= 6 else None

    specs = (
        ("monthly_resistance", df_m, arr_m, "Monthly", "resistance", "red", 2, 1, 24),
        ("monthly_support", df_m, arr_m, "Monthly", "support", "red", 2, 1, 24),
        ("weekly_resistance", df_w, arr_w, "Weekly", "resistance", "purple", 3, 3, 16),
        ("weekly_support", df_w, arr_w, "Weekly", "support", "purple", 3, 1, 16),
        ("daily_resistance", df_d, arr_d, "Daily", "resistance", "blue", 5, 15, 12),
        ("daily_support", df_d, arr_d, "Daily", "support", "blue", 5, 2, 12),
    )

    locks_in = symbol_locks if isinstance(symbol_locks, dict) else {}
    result: dict[str, dict[str, Any] | None] = {}
    for line_key, df_tf, arr_tf, tf_name, kind, color, order, grace, max_piv in specs:
        fresh = _fit_best_trendline(
            df_tf,
            tf_name,
            kind,
            color,
            order=order,
            grace_bars=grace,
            today_ts=eval_date,
            last_close=last_close,
            max_pivots=max_piv,
            prev_eval_ts=prev_eval_date,
            _arrays=arr_tf,
        )
        chosen, new_lock = _resolve_with_anchor_lock(
            df_tf=df_tf,
            arrays=arr_tf,
            fresh_line=fresh,
            saved_entry=locks_in.get(line_key),
            timeframe=tf_name,
            kind=kind,
            color=color,
            grace_bars=grace,
            last_close=last_close,
            now_iso=now_iso,
        )
        result[line_key] = chosen
        if out_locks is not None and new_lock is not None:
            out_locks[line_key] = new_lock

    return result


def classify_nifty_regime(
    nifty_close: float,
    nifty_ema20: float,
    nifty_ema50: float,
    max_parallel_trades: int = 3,
) -> tuple[str, int]:
    """Classify Nifty 50 regime into BULLISH, PULLBACK, or BEARISH with effective slot cap."""
    max_slots = max(0, int(max_parallel_trades))
    if nifty_close < nifty_ema50:
        return "BEARISH", 0
    if nifty_close > nifty_ema20 and nifty_ema20 >= nifty_ema50:
        return "BULLISH", max_slots
    return "PULLBACK", min(2, max_slots)


def compute_nifty50_regime_from_df(
    df_nsei: pd.DataFrame,
    max_parallel_trades: int = 3,
    now_ist: datetime | None = None,
    include_live: bool = False,
) -> dict[str, Any]:
    """Compute Nifty 50 (^NSEI) regime, EMAs, and 10D return from daily OHLCV."""
    norm = _normalize_index(df_nsei.dropna(subset=["Close"]))
    closed = drop_incomplete_daily_candle(norm, now_ist=now_ist, include_live=include_live)
    close = closed["Close"].astype(float)
    if len(close) < 2:
        raise YahooFinanceFetchError("Insufficient ^NSEI daily bars for regime calculation.")

    nifty_close = round(float(close.iloc[-1]), 2)
    nifty_ema20 = round(float(close.ewm(span=20, adjust=False).mean().iloc[-1]), 2)
    nifty_ema50 = round(float(close.ewm(span=50, adjust=False).mean().iloc[-1]), 2)
    ref_10d = float(close.iloc[-11]) if len(close) >= 11 else float(close.iloc[0])
    nifty_10d_return_pct = round(((nifty_close / ref_10d) - 1.0) * 100.0, 2) if ref_10d > 0 else 0.0
    regime, effective_max_slots = classify_nifty_regime(
        nifty_close, nifty_ema20, nifty_ema50, max_parallel_trades=max_parallel_trades
    )

    return {
        "regime": regime,
        "nifty_close": nifty_close,
        "nifty_ema20": nifty_ema20,
        "nifty_ema50": nifty_ema50,
        "nifty_10d_return_pct": nifty_10d_return_pct,
        "effective_max_slots": effective_max_slots,
        "candle_date": closed.index[-1].strftime("%Y-%m-%d"),
    }


def fetch_nifty50_regime(
    now_ist: datetime | None = None,
    include_live: bool = False,
    max_parallel_trades: int = 3,
    df_nsei: pd.DataFrame | None = None,
    max_retries: int = 3,
) -> dict[str, Any]:
    """Fetch ^NSEI 1y daily bars via yfinance and classify Nifty 50 market regime."""
    if df_nsei is not None:
        return compute_nifty50_regime_from_df(
            df_nsei, max_parallel_trades=max_parallel_trades, now_ist=now_ist, include_live=include_live
        )

    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            raw = yf.Ticker("^NSEI").history(period="1y", interval="1d", auto_adjust=True)
            if raw is None or raw.empty:
                raise YahooFinanceFetchError("Empty ^NSEI OHLCV response from Yahoo Finance.")
            return compute_nifty50_regime_from_df(
                raw, max_parallel_trades=max_parallel_trades, now_ist=now_ist, include_live=include_live
            )
        except Exception as exc:
            last_err = exc
            if attempt < max_retries:
                time.sleep(1.5 * attempt)

    print(f"[WARN] Could not fetch ^NSEI regime ({last_err}); defaulting to BULLISH.", flush=True)
    return {
        "regime": "BULLISH",
        "nifty_close": 0.0,
        "nifty_ema20": 0.0,
        "nifty_ema50": 0.0,
        "nifty_10d_return_pct": 0.0,
        "effective_max_slots": max(0, int(max_parallel_trades)),
        "candle_date": (now_ist or datetime.now(IST)).astimezone(IST).strftime("%Y-%m-%d"),
        "error": str(last_err),
    }


def classify_trendline_pattern(
    trendlines: dict[str, dict[str, Any] | None],
    last_close: float,
    df_daily: pd.DataFrame | None = None,
) -> tuple[str, float]:
    """Classify chart geometry using Daily (or Weekly) resistance & support normalized slopes."""
    if last_close <= 0:
        return "NONE", 0.0

    res = trendlines.get("daily_resistance")
    sup = trendlines.get("daily_support")
    if res is None or sup is None:
        res = trendlines.get("weekly_resistance")
        sup = trendlines.get("weekly_support")
    if res is None or sup is None:
        return "NONE", 0.0

    rel_res = float(res["slope_per_day"]) / last_close
    rel_sup = float(sup["slope_per_day"]) / last_close
    y_res = float(res["y_today"])
    y_sup = float(sup["y_today"])

    converging = (rel_res < rel_sup) and (y_res >= y_sup * 0.98)

    # 1. Ascending Triangle: flat resistance, rising support
    if converging and abs(rel_res) <= 0.0005 and rel_sup > 0.0005:
        return "ASCENDING_TRIANGLE", 4.0

    # 2. Descending Triangle: falling resistance, flat support
    if converging and rel_res < -0.0005 and abs(rel_sup) <= 0.0005:
        return "DESCENDING_TRIANGLE", -10.0

    # 3. Symmetrical Triangle: falling resistance, rising support
    if converging and rel_res < -0.0005 and rel_sup > 0.0005:
        return "SYMMETRICAL_TRIANGLE", 2.0

    # 4. Rising Wedge: rising resistance, steeper rising support
    if converging and rel_res > 0.0 and rel_sup > rel_res:
        return "RISING_WEDGE", -6.0

    # 5. Bull Flag / Parallel Channel: parallel gentle pullback/channel after prior rally
    is_parallel = abs(rel_res - rel_sup) <= 0.0004 and -0.0035 <= rel_res <= 0.0010 and y_res > y_sup
    if is_parallel:
        prior_rally = True
        if df_daily is not None and len(df_daily) >= 30:
            closes = df_daily["Close"].astype(float)
            base_idx = -60 if len(closes) >= 60 else 0
            anchor_end = -20 if len(closes) >= 60 else -10
            prior_rally = float(closes.iloc[anchor_end]) > float(closes.iloc[base_idx]) * 1.04
        if prior_rally:
            return "BULL_CHANNEL", 2.5

    # 6. Falling Wedge: falling resistance, gentler falling support (converging)
    if converging and rel_res < -0.0005 and rel_sup < 0.0 and rel_sup > rel_res:
        return "FALLING_WEDGE", 4.0

    return "NONE", 0.0


def detect_setup_events(
    df_daily: pd.DataFrame,
    indicators: dict[str, Any],
    trendlines: dict[str, dict[str, Any] | None],
) -> list[dict[str, Any]]:
    """Detect BREAKOUT, RETEST, and SUPPORT_BOUNCE events from projected trendlines."""
    close = indicators["last_close"]
    prev_close = indicators["prev_close"]
    vol_ratio = indicators["volume_vs_20d_avg"]
    ema_50 = indicators.get("ema_50", indicators["sma_50"])
    ema_50_rising = bool(indicators.get("ema_50_rising", True))
    sma_50 = indicators["sma_50"]
    sma_200 = indicators["sma_200"]
    rsi = indicators["rsi_14"]
    is_green = indicators["is_green"]
    medium_uptrend = (ema_50 is not None and ema_50 > 0 and close > ema_50 and ema_50_rising)

    events: list[dict[str, Any]] = []
    tail_25 = df_daily.tail(25)

    for key, line in trendlines.items():
        if line is None:
            continue
        y_today = line["y_today"]
        if y_today <= 0:
            continue

        if line["kind"] == "resistance":
            pct_above = ((close - y_today) / y_today) * 100.0
            y_prev = project_line_at(line, df_daily.index[-2]) if len(df_daily) >= 2 else y_today

            # 1. BREAKOUT: Close 0% to +3% above resistance + volume >= 1.25x
            if 0.0 <= pct_above <= 3.0 and vol_ratio >= 1.25 and prev_close <= y_prev * 1.015:
                events.append({
                    "setup_type": "BREAKOUT",
                    "timeframe": line["timeframe"],
                    "line_key": key,
                    "line_level": y_today,
                    "touches": line["touches"],
                    "distance_pct": round(pct_above, 2),
                    "note": f"Broke above {line['timeframe']} resistance (₹{y_today:,.2f}, +{pct_above:.2f}%) on {vol_ratio:.2f}x vol.",
                })

            # 2. RETEST: Broke above resistance in last 15 sessions & currently within ±1.8% (require medium uptrend)
            if medium_uptrend and abs(pct_above) <= 1.8 and len(tail_25) >= 16:
                proj = np.array([project_line_at(line, ts) for ts in tail_25.index], dtype=float)
                closes_25 = tail_25["Close"].to_numpy(dtype=float)
                had_prior_below = bool(np.any(closes_25[:-1] < proj[:-1] * 0.998))
                recent_cross = False
                for idx in range(max(1, len(closes_25) - 15), len(closes_25) - 1):
                    if closes_25[idx] > proj[idx] and closes_25[idx - 1] <= proj[idx - 1] * 1.002:
                        recent_cross = True
                        break
                if had_prior_below and recent_cross:
                    events.append({
                        "setup_type": "RETEST",
                        "timeframe": line["timeframe"],
                        "line_key": key,
                        "line_level": y_today,
                        "touches": line["touches"],
                        "distance_pct": round(pct_above, 2),
                        "note": f"Retesting broken {line['timeframe']} trendline (₹{y_today:,.2f}, {pct_above:+.2f}%).",
                    })

        elif line["kind"] == "support" and line["timeframe"] in ("Weekly", "Daily"):
            # 3. SUPPORT_BOUNCE: Above 200 SMA & rising 50 EMA, within +2% of rising Weekly/Daily support, green close, RSI 42-66
            pct_above = ((close - y_today) / y_today) * 100.0
            rising_or_flat = line["slope_per_day"] >= -0.0004 * close
            if (
                medium_uptrend
                and sma_200 is not None
                and close > sma_200
                and is_green
                and 42.0 <= rsi <= 66.0
                and rising_or_flat
                and 0.0 <= pct_above <= 2.0
            ):
                events.append({
                    "setup_type": "SUPPORT_BOUNCE",
                    "timeframe": line["timeframe"],
                    "line_key": key,
                    "line_level": y_today,
                    "touches": line["touches"],
                    "distance_pct": round(pct_above, 2),
                    "note": f"Green bounce off {line['timeframe']} support (₹{y_today:,.2f}, +{pct_above:.2f}%) with RSI {rsi:.1f}.",
                })

    # Also check 50 SMA SUPPORT_BOUNCE if above 200 SMA & rising 50 EMA, green close, RSI 42-66
    if medium_uptrend and sma_200 is not None and close > sma_200 and is_green and 42.0 <= rsi <= 66.0:
        pct_sma50 = ((close - sma_50) / sma_50) * 100.0 if sma_50 > 0 else 999.0
        if 0.0 <= pct_sma50 <= 2.0:
            events.append({
                "setup_type": "SUPPORT_BOUNCE",
                "timeframe": "50 SMA",
                "line_key": "sma_50",
                "line_level": sma_50,
                "touches": 2,
                "distance_pct": round(pct_sma50, 2),
                "note": f"Green bounce within +{pct_sma50:.2f}% of 50 SMA (₹{sma_50:,.2f}) above 200 SMA.",
            })

    # Deduplicate keeping highest priority per (setup_type, timeframe)
    priority = {"BREAKOUT": 3, "RETEST": 2, "SUPPORT_BOUNCE": 1}
    tf_priority = {"Monthly": 3, "Weekly": 2, "Daily": 1, "50 SMA": 0}
    events.sort(key=lambda e: (-priority.get(e["setup_type"], 0), -tf_priority.get(e["timeframe"], 0), -e["touches"]))
    return events


def _override(overrides: dict[str, Any], key: str) -> float | None:
    val = overrides.get(key)
    if val is None or val == "":
        return None
    num = float(val)
    return round_tick(num) if math.isfinite(num) and num > 0 else None


def compute_trade_levels(
    indicators: dict[str, Any],
    trendlines: dict[str, dict[str, Any] | None],
    events: list[dict[str, Any]],
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute ordered SL 1, SL 2, Entry 1, Entry 2, Target 1, Target 2 anchored to trendlines & ATR."""
    ovr = overrides or {}
    close = indicators["last_close"]
    atr = indicators["atr_14"]
    ema_20 = indicators["ema_20"]
    sma_50 = indicators["sma_50"]
    sma_200 = indicators["sma_200"]
    sw_h20 = indicators["swing_high_20d"]
    sw_l20 = indicators["swing_low_20d"]
    sw_h60 = indicators["swing_high_60d"]
    sw_l60 = indicators["swing_low_60d"]
    high_52w = indicators["high_52w"]
    low_52w = indicators["low_52w"]

    tl_ds = trendlines["daily_support"]["y_today"] if trendlines.get("daily_support") else None
    tl_ws = trendlines["weekly_support"]["y_today"] if trendlines.get("weekly_support") else None
    tl_ms = trendlines["monthly_support"]["y_today"] if trendlines.get("monthly_support") else None
    tl_dr = trendlines["daily_resistance"]["y_today"] if trendlines.get("daily_resistance") else None
    tl_wr = trendlines["weekly_resistance"]["y_today"] if trendlines.get("weekly_resistance") else None
    tl_mr = trendlines["monthly_resistance"]["y_today"] if trendlines.get("monthly_resistance") else None

    daily_support = _override(ovr, "daily_support") or round_tick(
        max(0.05, tl_ds if (tl_ds and tl_ds <= close * 1.01) else min(close - 0.25 * atr, max(sw_l20, ema_20 - 0.25 * atr)))
    )
    weekly_support = _override(ovr, "weekly_support") or round_tick(
        max(0.05, tl_ws if (tl_ws and tl_ws < close) else min(daily_support - 0.25 * atr, max(sw_l60, sma_50 - 0.5 * atr)))
    )
    monthly_support = _override(ovr, "monthly_support") or round_tick(
        max(0.05, tl_ms if (tl_ms and tl_ms < close) else (sma_200 if (sma_200 is not None and sma_200 < weekly_support) else low_52w))
    )

    daily_resistance = _override(ovr, "daily_resistance") or round_tick(
        tl_dr if (tl_dr and tl_dr > daily_support) else max(sw_h20, close + 0.35 * atr)
    )
    weekly_resistance = _override(ovr, "weekly_resistance") or round_tick(
        tl_wr if (tl_wr and tl_wr > close) else max(sw_h60, daily_resistance + 0.5 * atr)
    )
    monthly_resistance = _override(ovr, "monthly_resistance") or round_tick(
        tl_mr if (tl_mr and tl_mr > close) else max(high_52w, weekly_resistance + 0.5 * atr)
    )

    primary = events[0] if events else None

    # Entry 1 (Dip / Support / Retest)
    man_e1 = _override(ovr, "entry_1")
    if man_e1 is not None:
        entry_1 = man_e1
    elif primary and primary["setup_type"] in ("RETEST", "SUPPORT_BOUNCE") and primary["line_level"] <= close * 1.005:
        entry_1 = round_tick(max(0.05, primary["line_level"]))
    else:
        dip_cand = max(daily_support, min(ema_20, close - 0.45 * atr))
        if dip_cand > close * 1.002:
            dip_cand = close - 0.4 * atr
        entry_1 = round_tick(max(0.05, min(dip_cand, close)))

    # Entry 2 (Breakout / Momentum Confirmation Trigger)
    man_e2 = _override(ovr, "entry_2")
    if man_e2 is not None:
        entry_2 = man_e2
    elif primary and primary["setup_type"] == "BREAKOUT":
        # Immediate breakout confirmation above close/high or next resistance
        entry_2 = round_tick(max(close + 0.25 * atr, entry_1 + 0.9 * atr))
    else:
        res_anchor = max(daily_resistance + 0.05, sw_h20 + 0.05)
        if res_anchor <= close:
            res_anchor = close + 0.5 * atr
        entry_2 = round_tick(max(res_anchor, entry_1 + 1.0 * atr))
    if entry_2 <= entry_1:
        entry_2 = round_tick(entry_1 + max(0.5 * atr, 0.10))

    # SL 1 (Initial Stop Loss below Entry 1, enforcing >= max(1.25 * atr_14, 2.5% * entry_1))
    man_sl1 = _override(ovr, "sl_1")
    if man_sl1 is not None:
        sl_1 = man_sl1
    else:
        min_stop_dist = max(1.25 * atr, 0.025 * entry_1)
        structural_sl = daily_support - 0.45 * atr
        atr_cap = entry_1 - min_stop_dist
        atr_floor = entry_1 - max(2.0 * atr, min_stop_dist)
        raw_sl1 = min(atr_cap, max(atr_floor, structural_sl))
        floored_sl1 = math.floor((raw_sl1 + 1e-9) / NSE_TICK_SIZE) * NSE_TICK_SIZE
        sl_1 = round(max(NSE_TICK_SIZE, floored_sl1), 2)
        if entry_1 - sl_1 < min_stop_dist - 1e-6:
            sl_1 = round(max(NSE_TICK_SIZE, sl_1 - NSE_TICK_SIZE), 2)
    if sl_1 >= entry_1:
        sl_1 = round_tick(max(0.05, entry_1 - max(atr, 0.025 * entry_1, 0.10)))

    # SL 2 (Trailing Stop Loss after Entry 2 fills)
    man_sl2 = _override(ovr, "sl_2")
    if man_sl2 is not None:
        sl_2 = man_sl2
    else:
        trail_target = max(sl_1 + 0.4 * (entry_2 - sl_1), min(entry_1, entry_2 - 1.25 * atr))
        trail_target = min(trail_target, entry_2 - 0.65 * atr)
        sl_2 = round_tick(max(sl_1 + 0.05, trail_target))
    if sl_2 <= sl_1:
        sl_2 = round_tick(sl_1 + 0.05)
    if sl_2 >= entry_2:
        sl_2 = round_tick(max(sl_1 + 0.05, entry_2 - max(0.5 * atr, 0.10)))

    # Target 1 & Target 2
    swing_range = max(entry_2 - entry_1, 1.2 * atr)
    risk_e2 = max(entry_2 - sl_2, atr)

    man_t1 = _override(ovr, "target_1")
    if man_t1 is not None:
        target_1 = man_t1
    else:
        t1_cand = max(entry_2 + 1.5 * atr, entry_2 + 0.9 * swing_range)
        if weekly_resistance > entry_2 + 0.75 * atr and weekly_resistance < entry_2 + 3.5 * atr:
            t1_cand = max(t1_cand, weekly_resistance)
        target_1 = round_tick(t1_cand)
    if target_1 <= entry_2:
        target_1 = round_tick(entry_2 + max(atr, 0.15))

    man_t2 = _override(ovr, "target_2")
    if man_t2 is not None:
        target_2 = man_t2
        if man_t1 is None and target_1 >= target_2:
            target_1 = round_tick(max(entry_2 + 0.05, target_2 - max(atr, 0.15)))
            if target_1 >= target_2:
                target_1 = round_tick(max(0.05, target_2 - 0.05))
    else:
        t2_cand = max(target_1 + 1.5 * atr, entry_2 + 2.2 * risk_e2, entry_2 + 1.65 * swing_range)
        if monthly_resistance > target_1 + 0.5 * atr and monthly_resistance < target_1 + 4.5 * atr:
            t2_cand = max(t2_cand, monthly_resistance)
        target_2 = round_tick(t2_cand)
    if target_2 <= target_1 and man_t2 is None:
        target_2 = round_tick(target_1 + max(atr, 0.15))

    return {
        "sl_1": sl_1,
        "sl_2": sl_2,
        "entry_1": entry_1,
        "entry_2": entry_2,
        "target_1": target_1,
        "target_2": target_2,
        "sr_lines": {
            "monthly_support": monthly_support,
            "weekly_support": weekly_support,
            "daily_support": daily_support,
            "daily_resistance": daily_resistance,
            "weekly_resistance": weekly_resistance,
            "monthly_resistance": monthly_resistance,
            "has_manual_overrides": any(
                _override(ovr, k) is not None
                for k in (
                    "monthly_support",
                    "weekly_support",
                    "daily_support",
                    "daily_resistance",
                    "weekly_resistance",
                    "monthly_resistance",
                    "entry_1",
                    "entry_2",
                    "sl_1",
                    "sl_2",
                    "target_1",
                    "target_2",
                )
            ),
        },
    }


def calculate_delivery_charges(
    buy_orders: list[tuple[int, float]],
    sell_orders: list[tuple[int, float]],
    broker: str,
    sell_days: int = 1,
) -> dict[str, float]:
    """Calculate exact Indian NSE equity delivery transaction charges."""
    broker_norm = normalize_broker(broker)
    fee_cfg = BROKER_FEE_CONFIG[broker_norm]

    active_buys = [(int(q), float(p)) for q, p in buy_orders if q > 0 and p > 0]
    active_sells = [(int(q), float(p)) for q, p in sell_orders if q > 0 and p > 0]

    buy_value = sum(q * p for q, p in active_buys)
    sell_value = sum(q * p for q, p in active_sells)
    turnover = buy_value + sell_value

    if turnover <= 0:
        return {
            "buy_value": 0.0,
            "sell_value": 0.0,
            "turnover": 0.0,
            "orders_count": 0,
            "brokerage": 0.0,
            "stt": 0.0,
            "stamp_duty": 0.0,
            "exchange_sebi": 0.0,
            "gst": 0.0,
            "dp_charge": 0.0,
            "total_charges": 0.0,
        }

    orders_count = len(active_buys) + len(active_sells)
    brokerage = fee_cfg["brokerage_per_order"] * orders_count
    stt = 0.001 * buy_value + 0.001 * sell_value
    stamp_duty = 0.00015 * buy_value
    exchange_txn = 0.0000297 * turnover
    sebi_fee = 0.000001 * turnover
    exchange_sebi = exchange_txn + sebi_fee
    gst = 0.18 * (brokerage + exchange_sebi)
    dp_charge = (fee_cfg["dp_per_sell_day"] * max(1, sell_days)) if sell_value > 0 else 0.0
    total_charges = brokerage + stt + stamp_duty + exchange_sebi + gst + dp_charge

    return {
        "buy_value": round(buy_value, 2),
        "sell_value": round(sell_value, 2),
        "turnover": round(turnover, 2),
        "orders_count": orders_count,
        "brokerage": round(brokerage, 2),
        "stt": round(stt, 2),
        "stamp_duty": round(stamp_duty, 2),
        "exchange_sebi": round(exchange_sebi, 2),
        "gst": round(gst, 2),
        "dp_charge": round(dp_charge, 2),
        "total_charges": round(total_charges, 2),
    }


def _evaluate_two_tranche_scenario(
    qty_1: int,
    qty_2: int,
    levels: dict[str, Any],
    broker: str,
) -> dict[str, Any]:
    e1, e2 = levels["entry_1"], levels["entry_2"]
    sl1, sl2 = levels["sl_1"], levels["sl_2"]
    t1, t2 = levels["target_1"], levels["target_2"]
    total_qty = qty_1 + qty_2

    charges_a = calculate_delivery_charges([(qty_1, e1)], [(qty_1, sl1)], broker, sell_days=1)
    gross_pnl_a = qty_1 * (sl1 - e1)
    net_pnl_a = gross_pnl_a - charges_a["total_charges"]

    if qty_2 > 0:
        charges_b = calculate_delivery_charges(
            [(qty_1, e1), (qty_2, e2)],
            [(total_qty, sl2)],
            broker,
            sell_days=1,
        )
        gross_pnl_b = qty_1 * (sl2 - e1) + qty_2 * (sl2 - e2)
        net_pnl_b = gross_pnl_b - charges_b["total_charges"]
    else:
        charges_b = charges_a
        gross_pnl_b = gross_pnl_a
        net_pnl_b = net_pnl_a

    if net_pnl_a <= net_pnl_b:
        worst_case_net_loss = round(max(0.0, -net_pnl_a), 2)
        stopped_charges = charges_a
        stopped_gross_pnl = round(gross_pnl_a, 2)
        stopped_net_pnl = round(net_pnl_a, 2)
        worst_branch = "Tranche 1 -> SL 1"
    else:
        worst_case_net_loss = round(max(0.0, -net_pnl_b), 2)
        stopped_charges = charges_b
        stopped_gross_pnl = round(gross_pnl_b, 2)
        stopped_net_pnl = round(net_pnl_b, 2)
        worst_branch = "Both Tranches -> SL 2"

    buys_full = [(qty_1, e1)] + ([(qty_2, e2)] if qty_2 > 0 else [])
    target_charges = calculate_delivery_charges(buys_full, [(total_qty, t2)], broker, sell_days=1)
    target_gross_pnl = qty_1 * (t2 - e1) + qty_2 * (t2 - e2)
    target_net_pnl = target_gross_pnl - target_charges["total_charges"]

    t1_charges = calculate_delivery_charges(buys_full, [(total_qty, t1)], broker, sell_days=1)
    t1_net_pnl = (qty_1 * (t1 - e1) + qty_2 * (t1 - e2)) - t1_charges["total_charges"]

    capital_deployed = round(qty_1 * e1 + qty_2 * e2, 2)
    avg_entry = round(capital_deployed / total_qty, 2) if total_qty > 0 else 0.0
    rr_ratio = round(target_net_pnl / worst_case_net_loss, 2) if worst_case_net_loss > 0 else 0.0

    return {
        "style": "two_tranche",
        "label": "Two-Tranche",
        "qty_1": qty_1,
        "qty_2": qty_2,
        "total_qty": total_qty,
        "avg_entry": avg_entry,
        "capital_deployed": capital_deployed,
        "worst_case_net_loss": worst_case_net_loss,
        "worst_case_branch": worst_branch,
        "net_profit_at_t1": round(t1_net_pnl, 2),
        "net_profit_at_t2": round(target_net_pnl, 2),
        "net_rr_ratio": rr_ratio,
        "stopped_out": {
            "gross_pnl": stopped_gross_pnl,
            "net_pnl": stopped_net_pnl,
            "charges": stopped_charges,
        },
        "target_hit": {
            "gross_pnl": round(target_gross_pnl, 2),
            "net_pnl": round(target_net_pnl, 2),
            "charges": target_charges,
        },
    }


def _evaluate_single_shot_scenario(
    style_key: str,
    label: str,
    qty: int,
    entry_price: float,
    sl_price: float,
    t1_price: float,
    t2_price: float,
    broker: str,
) -> dict[str, Any]:
    if qty <= 0:
        zero_charges = calculate_delivery_charges([], [], broker)
        return {
            "style": style_key,
            "label": label,
            "qty": 0,
            "entry_price": entry_price,
            "sl_price": sl_price,
            "capital_deployed": 0.0,
            "worst_case_net_loss": 0.0,
            "net_profit_at_t1": 0.0,
            "net_profit_at_t2": 0.0,
            "net_rr_ratio": 0.0,
            "stopped_out": {"gross_pnl": 0.0, "net_pnl": 0.0, "charges": zero_charges},
            "target_hit": {"gross_pnl": 0.0, "net_pnl": 0.0, "charges": zero_charges},
        }

    stop_charges = calculate_delivery_charges([(qty, entry_price)], [(qty, sl_price)], broker, sell_days=1)
    stop_gross = qty * (sl_price - entry_price)
    stop_net = stop_gross - stop_charges["total_charges"]
    worst_loss = round(max(0.0, -stop_net), 2)

    t1_charges = calculate_delivery_charges([(qty, entry_price)], [(qty, t1_price)], broker, sell_days=1)
    t1_net = qty * (t1_price - entry_price) - t1_charges["total_charges"]

    t2_charges = calculate_delivery_charges([(qty, entry_price)], [(qty, t2_price)], broker, sell_days=1)
    t2_gross = qty * (t2_price - entry_price)
    t2_net = t2_gross - t2_charges["total_charges"]

    return {
        "style": style_key,
        "label": label,
        "qty": qty,
        "entry_price": entry_price,
        "sl_price": sl_price,
        "capital_deployed": round(qty * entry_price, 2),
        "worst_case_net_loss": worst_loss,
        "net_profit_at_t1": round(t1_net, 2),
        "net_profit_at_t2": round(t2_net, 2),
        "net_rr_ratio": round(t2_net / worst_loss, 2) if worst_loss > 0 else 0.0,
        "stopped_out": {
            "gross_pnl": round(stop_gross, 2),
            "net_pnl": round(stop_net, 2),
            "charges": stop_charges,
        },
        "target_hit": {
            "gross_pnl": round(t2_gross, 2),
            "net_pnl": round(t2_net, 2),
            "charges": t2_charges,
        },
    }


def _build_sizing_note(
    qty: int,
    entry_price: float,
    capital_inr: float,
    max_net_risk_inr: float,
    worst_loss: float,
) -> str:
    if qty == 0:
        if entry_price > capital_inr:
            return f"1 share (₹{entry_price:,.2f}) exceeds ₹{capital_inr:,.0f} capital."
        return f"1 share risk + charges exceeds ₹{max_net_risk_inr:,.0f} max risk cap."
    return f"Risk ₹{worst_loss:,.2f} / ₹{max_net_risk_inr:,.0f} cap"


def compute_position_sizing(
    levels: dict[str, Any],
    capital_inr: float,
    max_net_risk_inr: float,
    broker: str,
) -> dict[str, Any]:
    """Compute exact position sizing across all 3 execution styles capped by capital & net risk."""
    e1, e2 = levels["entry_1"], levels["entry_2"]
    sl1, sl2 = levels["sl_1"], levels["sl_2"]
    t1, t2 = levels["target_1"], levels["target_2"]

    max_q1 = int(capital_inr // e1) if e1 > 0 else 0
    best_pair: tuple[int, int] = (0, 0)
    best_eval: dict[str, Any] | None = None
    best_score: tuple[int, int, int, int] = (-1, -1, -1, -10**9)

    for q1 in range(1, max_q1 + 1):
        rem_cap = capital_inr - q1 * e1
        max_q2 = int(rem_cap // e2) if e2 > 0 else 0
        for q2 in range(0, max_q2 + 1):
            ev = _evaluate_two_tranche_scenario(q1, q2, levels, broker)
            if ev["capital_deployed"] <= capital_inr and ev["worst_case_net_loss"] <= max_net_risk_inr:
                has_both = 1 if q2 >= 1 else 0
                total_q = q1 + q2
                t1_cap_share = (q1 * e1) / ev["capital_deployed"] if ev["capital_deployed"] > 0 else 0.0
                # Prefer 60% T1 / 40% T2 capital allocation (reduces flat CDSL DP fee drag per T1 delivery)
                is_target_split = 1 if (has_both and 0.45 <= t1_cap_share <= 0.72 and q1 >= q2) else 0
                split_closeness = -int(round(abs(t1_cap_share - 0.60) * 1000))
                score = (is_target_split, has_both, total_q, split_closeness)
                if score > best_score:
                    best_score = score
                    best_pair = (q1, q2)
                    best_eval = ev

    if best_eval is None:
        zero_charges = calculate_delivery_charges([], [], broker)
        best_eval = {
            "style": "two_tranche",
            "label": "Two-Tranche",
            "qty_1": 0,
            "qty_2": 0,
            "total_qty": 0,
            "avg_entry": 0.0,
            "capital_deployed": 0.0,
            "worst_case_net_loss": 0.0,
            "worst_case_branch": "Capital/Risk budget too small for 1 share",
            "net_profit_at_t1": 0.0,
            "net_profit_at_t2": 0.0,
            "net_rr_ratio": 0.0,
            "stopped_out": {"gross_pnl": 0.0, "net_pnl": 0.0, "charges": zero_charges},
            "target_hit": {"gross_pnl": 0.0, "net_pnl": 0.0, "charges": zero_charges},
        }
    best_eval["sizing_note"] = _build_sizing_note(
        best_pair[0] + best_pair[1], e1, capital_inr, max_net_risk_inr, best_eval["worst_case_net_loss"]
    )

    dip_qty = 0
    max_dip = int(capital_inr // e1) if e1 > 0 else 0
    for q in range(1, max_dip + 1):
        ev = _evaluate_single_shot_scenario("single_shot_dip", "Single-Shot Dip", q, e1, sl1, t1, t2, broker)
        if ev["capital_deployed"] <= capital_inr and ev["worst_case_net_loss"] <= max_net_risk_inr:
            dip_qty = q
        else:
            break
    dip_eval = _evaluate_single_shot_scenario(
        "single_shot_dip", "Single-Shot Dip", dip_qty, e1, sl1, t1, t2, broker
    )
    dip_eval["sizing_note"] = _build_sizing_note(
        dip_qty, e1, capital_inr, max_net_risk_inr, dip_eval["worst_case_net_loss"]
    )

    bo_qty = 0
    max_bo = int(capital_inr // e2) if e2 > 0 else 0
    for q in range(1, max_bo + 1):
        ev = _evaluate_single_shot_scenario("pure_breakout", "Pure Breakout", q, e2, sl2, t1, t2, broker)
        if ev["capital_deployed"] <= capital_inr and ev["worst_case_net_loss"] <= max_net_risk_inr:
            bo_qty = q
        else:
            break
    bo_eval = _evaluate_single_shot_scenario(
        "pure_breakout", "Pure Breakout", bo_qty, e2, sl2, t1, t2, broker
    )
    bo_eval["sizing_note"] = _build_sizing_note(
        bo_qty, e2, capital_inr, max_net_risk_inr, bo_eval["worst_case_net_loss"]
    )

    return {
        "two_tranche": best_eval,
        "single_shot_dip": dip_eval,
        "pure_breakout": bo_eval,
    }


def _gtt_buy_pair(price: float, slippage_pct: float = 0.0025) -> dict[str, float]:
    trigger = round_tick(price)
    buffer = max(NSE_TICK_SIZE, round_tick(trigger * slippage_pct))
    return {"trigger": trigger, "limit": round_tick(trigger + buffer)}


def _gtt_sell_pair(price: float, slippage_pct: float = 0.0025) -> dict[str, float]:
    trigger = round_tick(price)
    buffer = max(NSE_TICK_SIZE, round_tick(trigger * slippage_pct))
    return {"trigger": trigger, "limit": round_tick(max(NSE_TICK_SIZE, trigger - buffer))}


def compute_gtt_orders(levels: dict[str, Any], sizing: dict[str, Any]) -> dict[str, Any]:
    """Generate exact NSE tick-aligned GTT Trigger and Limit prices."""
    tt = sizing["two_tranche"]
    qty_1 = tt["qty_1"]
    qty_2 = tt["qty_2"]
    total_qty = tt["total_qty"]

    entry_1_gtt = _gtt_buy_pair(levels["entry_1"])
    sl_1_gtt = _gtt_sell_pair(levels["sl_1"])
    entry_2_gtt = _gtt_buy_pair(levels["entry_2"])
    oco_target_gtt = _gtt_sell_pair(levels["target_2"])
    oco_sl_gtt = _gtt_sell_pair(levels["sl_2"])

    return {
        "entry_1": {"title": "Entry 1 — Dip Buy GTT", "side": "BUY", "qty": qty_1, **entry_1_gtt},
        "sl_1": {"title": "SL 1 — Initial Stop GTT", "side": "SELL", "qty": qty_1, **sl_1_gtt},
        "entry_2": {"title": "Entry 2 — Breakout Buy GTT", "side": "BUY", "qty": qty_2, **entry_2_gtt},
        "final_oco_sell": {
            "title": "Final OCO Sell GTT",
            "side": "SELL (OCO)",
            "qty": total_qty,
            "target_price": levels["target_2"],
            "target_1_reference": levels["target_1"],
            "target_trigger": oco_target_gtt["trigger"],
            "target_limit": oco_target_gtt["limit"],
            "sl_trigger": oco_sl_gtt["trigger"],
            "sl_limit": oco_sl_gtt["limit"],
        },
    }


def score_candidate(
    indicators: dict[str, Any],
    sizing: dict[str, Any],
    events: list[dict[str, Any]],
    pattern_score_delta: float = 0.0,
    rs_outperforms: bool = False,
) -> tuple[float, float]:
    """Score a stock (0-100) and return (score, best_estimated_rr)."""
    close = indicators["last_close"]
    ema_20 = indicators["ema_20"]
    sma_50 = indicators["sma_50"]
    sma_200 = indicators["sma_200"]
    rsi = indicators["rsi_14"]
    vol_ratio = indicators["volume_vs_20d_avg"]

    best_rr = max(
        sizing["two_tranche"]["net_rr_ratio"],
        sizing["single_shot_dip"]["net_rr_ratio"],
        sizing["pure_breakout"]["net_rr_ratio"],
    )

    # 1. Trendline event quality (up to 35 pts)
    event_pts = 0.0
    if events:
        top = events[0]
        type_pts = {"BREAKOUT": 22.0, "RETEST": 19.0, "SUPPORT_BOUNCE": 15.0}.get(top["setup_type"], 10.0)
        tf_pts = {"Monthly": 8.0, "Weekly": 6.0, "Daily": 4.0, "50 SMA": 3.0}.get(top["timeframe"], 2.0)
        touch_pts = min(5.0, float(top.get("touches", 2)))
        event_pts = min(35.0, type_pts + tf_pts + touch_pts)

    # 2. EMA / SMA alignment (up to 20 pts)
    align_pts = 0.0
    if close > ema_20:
        align_pts += 7.0
    if ema_20 > sma_50:
        align_pts += 7.0
    if sma_200 is not None and sma_50 > sma_200 and close > sma_200:
        align_pts += 6.0

    # 3. Volume expansion (up to 20 pts)
    vol_pts = min(20.0, max(0.0, (vol_ratio / 2.0) * 20.0))

    # 4. RSI swing zone (up to 15 pts; peak in 48–62)
    if 42.0 <= rsi <= 68.0:
        rsi_pts = max(4.0, 15.0 - abs(rsi - 55.0) * 0.65)
    else:
        rsi_pts = max(0.0, 8.0 - abs(rsi - 55.0) * 0.35)

    # 5. Risk:Reward >= 1.8 (up to 10 pts)
    rr_pts = min(10.0, max(0.0, ((best_rr - 1.5) / 3.0) * 10.0)) if best_rr >= 1.8 else 0.0

    rs_pts = 3.0 if rs_outperforms else 0.0
    raw_total = event_pts + align_pts + vol_pts + rsi_pts + rr_pts + rs_pts + float(pattern_score_delta)
    total = round(max(0.0, min(100.0, raw_total)), 1)
    return total, round(best_rr, 2)


def _load_previous_ready_symbols(swing_plan_path: Path | None) -> set[str]:
    """Read yesterday's READY NOW symbols from swing_plan.json for continuity tie-breaking."""
    if swing_plan_path is None or not swing_plan_path.is_file():
        return set()
    try:
        data = json.loads(swing_plan_path.read_text(encoding="utf-8"))
        return {
            str(s.get("symbol", "")).strip()
            for s in data.get("stocks", [])
            if isinstance(s, dict) and s.get("ai_analysis", {}).get("verdict") == "READY NOW"
        }
    except Exception:
        return set()


def run_stage1_scan(
    config_path: Path = DEFAULT_CONFIG_PATH,
    nifty100_path: Path = DEFAULT_NIFTY100_PATH,
    trendlines_state_path: Path | None = DEFAULT_TRENDLINES_STATE_PATH,
    previous_swing_plan_path: Path | None = None,
    now_ist: datetime | None = None,
    include_live: bool = False,
    df_nsei: pd.DataFrame | None = None,
    max_parallel_trades: int | None = None,
) -> dict[str, Any]:
    """Run Stage 1 Nifty 100 multi-timeframe trendline scan and shortlist top candidates."""
    cfg = load_config(config_path)
    universe = load_nifty100_universe(nifty100_path)

    if max_parallel_trades is None:
        funds_path = ROOT_DIR / "data" / "paper_funds.json"
        if funds_path.is_file():
            try:
                max_parallel_trades = int(json.loads(funds_path.read_text(encoding="utf-8")).get("max_parallel_trades", 3))
            except Exception:
                max_parallel_trades = 3
        else:
            max_parallel_trades = 3

    meta_by_ticker: dict[str, dict[str, str]] = {item["ticker"]: item for item in universe}
    pinned_set = set(cfg["pinned_watchlist"])
    all_tickers = [item["ticker"] for item in universe]
    for p_ticker in cfg["pinned_watchlist"]:
        if p_ticker not in meta_by_ticker:
            meta_by_ticker[p_ticker] = {
                "ticker": p_ticker,
                "symbol": p_ticker.replace(".NS", ""),
                "name": p_ticker.replace(".NS", ""),
                "industry": "Pinned Watchlist",
            }
            all_tickers.append(p_ticker)

    print(f"[Stage 1] Downloading 10y daily OHLCV for {len(all_tickers)} symbols...", flush=True)
    ohlcv_map = fetch_bulk_ohlcv(all_tickers, period="10y")
    print(f"[Stage 1] Fetched valid 10y OHLCV for {len(ohlcv_map)}/{len(all_tickers)} symbols.", flush=True)

    market_regime = fetch_nifty50_regime(
        now_ist=now_ist,
        include_live=include_live,
        max_parallel_trades=max_parallel_trades,
        df_nsei=df_nsei,
    )
    nifty_10d_ret = float(market_regime.get("nifty_10d_return_pct", 0.0))
    print(
        f"[Stage 1] Market Regime (^NSEI): {market_regime['regime']} | "
        f"Close ₹{market_regime['nifty_close']:,.2f} | EMA20 ₹{market_regime['nifty_ema20']:,.2f} | "
        f"EMA50 ₹{market_regime['nifty_ema50']:,.2f} | 10D {nifty_10d_ret:+.2f}% | "
        f"Slots={market_regime['effective_max_slots']}/{max_parallel_trades}",
        flush=True,
    )

    state_data = load_trendlines_state(trendlines_state_path) if trendlines_state_path is not None else {"locks": {}}
    locks_map: dict[str, Any] = dict(state_data.get("locks", {}))
    prev_ready_symbols = _load_previous_ready_symbols(previous_swing_plan_path)

    qualifying: list[dict[str, Any]] = []
    pinned_candidates: list[dict[str, Any]] = []
    setup_counts = {"BREAKOUT": 0, "RETEST": 0, "SUPPORT_BOUNCE": 0}

    for ticker in all_tickers:
        raw_daily = ohlcv_map.get(ticker)
        if raw_daily is None:
            continue
        df_daily = drop_incomplete_daily_candle(raw_daily, now_ist=now_ist, include_live=include_live)
        if len(df_daily) < 60:
            continue

        symbol = meta_by_ticker[ticker]["symbol"]
        updated_sym_locks: dict[str, Any] = {}
        indicators = compute_indicators(df_daily)
        rs_outperforms = bool(indicators["return_10d_pct"] > nifty_10d_ret)
        indicators["nifty_10d_return_pct"] = nifty_10d_ret
        indicators["rs_outperforms_nifty"] = rs_outperforms

        trendlines = detect_multitimeframe_trendlines(
            df_daily,
            now_ist=now_ist,
            include_live=include_live,
            symbol_locks=locks_map.get(symbol),
            out_locks=updated_sym_locks,
        )
        if updated_sym_locks:
            locks_map[symbol] = updated_sym_locks
        pattern_tag, pattern_score_delta = classify_trendline_pattern(
            trendlines,
            indicators["last_close"],
            df_daily=df_daily,
        )
        events = detect_setup_events(df_daily, indicators, trendlines)
        overrides = cfg["optional_levels"].get(ticker, {})
        levels = compute_trade_levels(indicators, trendlines, events, overrides=overrides)
        sizing = compute_position_sizing(levels, cfg["capital_inr"], cfg["max_net_risk_inr"], cfg["broker"])
        gtt_orders = compute_gtt_orders(levels, sizing)
        score, best_rr = score_candidate(
            indicators,
            sizing,
            events,
            pattern_score_delta=pattern_score_delta,
            rs_outperforms=rs_outperforms,
        )

        has_qty = (
            sizing["two_tranche"]["total_qty"] >= 1
            or sizing["single_shot_dip"]["qty"] >= 1
            or sizing["pure_breakout"]["qty"] >= 1
        )
        is_pinned = ticker in pinned_set
        qualifies = bool(events) and best_rr >= 1.8 and has_qty

        continuity_bonus = 0.0
        if qualifies and symbol in prev_ready_symbols:
            continuity_bonus = CONTINUITY_BONUS_POINTS
            score = round(min(100.0, score + continuity_bonus), 1)

        if not qualifies and not is_pinned:
            continue

        if events:
            setup_counts[events[0]["setup_type"]] = setup_counts.get(events[0]["setup_type"], 0) + 1

        candidate = {
            "ticker": ticker,
            "symbol": symbol,
            "name": meta_by_ticker[ticker]["name"],
            "industry": meta_by_ticker[ticker]["industry"],
            "is_pinned": is_pinned,
            "continuity_bonus": continuity_bonus,
            "pattern_tag": pattern_tag,
            "pattern_score_delta": pattern_score_delta,
            "swing_score": score,
            "best_rr": best_rr,
            "primary_setup": events[0]["setup_type"] if events else "PINNED_WATCH",
            "setup_events": events,
            "trendlines": trendlines,
            "indicators": indicators,
            "levels": levels,
            "sizing": sizing,
            "gtt_orders": gtt_orders,
            "df_daily": df_daily,
        }
        if is_pinned:
            pinned_candidates.append(candidate)
        if qualifies:
            qualifying.append(candidate)

    if trendlines_state_path is not None:
        save_trendlines_state(locks_map, state_path=trendlines_state_path, now_ist=now_ist)

    qualifying.sort(key=lambda c: (-c["swing_score"], -c["best_rr"], -c["indicators"]["volume_vs_20d_avg"]))

    max_ai = cfg["max_ai_candidates"]
    shortlist: list[dict[str, Any]] = []
    seen_tickers: set[str] = set()

    # Always include pinned_watchlist first/alongside top Nifty 100 picks
    for c in pinned_candidates:
        if c["ticker"] not in seen_tickers:
            shortlist.append(c)
            seen_tickers.add(c["ticker"])

    for c in qualifying:
        if c["ticker"] in seen_tickers:
            continue
        if len([x for x in shortlist if not x["is_pinned"]]) >= max_ai:
            break
        shortlist.append(c)
        seen_tickers.add(c["ticker"])

    print(
        f"[Stage 1] Qualifying trendline setups: {len(qualifying)}/{len(all_tickers)} | "
        f"Shortlisted for Stage 2: {len(shortlist)} (max_ai_candidates={max_ai}, pinned={len(pinned_candidates)}).",
        flush=True,
    )

    return {
        "config": cfg,
        "market_regime": market_regime,
        "total_scanned": len(all_tickers),
        "ohlcv_fetched": len(ohlcv_map),
        "qualifying_count": len(qualifying),
        "setup_counts": setup_counts,
        "shortlist": shortlist,
    }
