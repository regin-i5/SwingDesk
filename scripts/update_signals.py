#!/usr/bin/env python3
"""NSE Swing Trade Dashboard — Deterministic Quant Engine + Gemini Qualitative Agent.

Fetches 1-year daily OHLCV data from Yahoo Finance, computes technical indicators,
structural S/R and trade setup levels (respecting manual overrides in config.json),
exact Indian equity delivery charges (Zerodha & Upstox), risk-capped position sizing,
and GTT trigger/limit prices. Calls gemini-4-hydrogen via google-genai for qualitative
verdicts and rationale using structured JSON output.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf
from pydantic import BaseModel, Field

IST = ZoneInfo("Asia/Kolkata")
NSE_TICK_SIZE = 0.05
GEMINI_MODEL = "gemini-4-hydrogen"

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT_DIR / "config.json"
DEFAULT_OUTPUT_PATH = ROOT_DIR / "docs" / "data" / "swing_plan.json"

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


class StyleOutlook(BaseModel):
    win_rate_band: str = Field(
        description="Estimated win-rate band for this style on the current setup, e.g. '48%–55%'."
    )
    primary_failure_mode: str = Field(
        description="Concise 1-sentence primary failure mode for this execution style."
    )


class ExecutionStylesQualitative(BaseModel):
    two_tranche: StyleOutlook
    single_shot_dip: StyleOutlook
    pure_breakout: StyleOutlook


class StockQualitativeAnalysis(BaseModel):
    readiness_verdict: Literal[
        "READY NOW",
        "WAIT FOR PULLBACK",
        "WAIT FOR BREAKOUT",
        "AVOID",
    ] = Field(description="Actionable readiness classification based on price vs levels and momentum.")
    technical_rationale: list[str] = Field(
        description="Exactly 2 concise technical rationale bullets referencing the provided indicators and S/R.",
        min_length=2,
        max_length=2,
    )
    time_stop_and_rejection_rule: str = Field(
        description="Concise time-stop horizon (in trading days) and price/volume rejection invalidation rule."
    )
    execution_style_outlook: ExecutionStylesQualitative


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

    watchlist = cfg.get("watchlist", [])
    if not isinstance(watchlist, list) or not watchlist:
        raise ValueError("config.json 'watchlist' must be a non-empty list of NSE tickers.")

    capital_inr = float(cfg.get("capital_inr", 0))
    max_net_risk_inr = float(cfg.get("max_net_risk_inr", 0))
    if capital_inr <= 0 or max_net_risk_inr <= 0:
        raise ValueError("config.json 'capital_inr' and 'max_net_risk_inr' must be positive numbers.")

    broker = normalize_broker(str(cfg.get("broker", "Zerodha")))
    optional_levels = cfg.get("optional_levels", {})
    if not isinstance(optional_levels, dict):
        optional_levels = {}

    return {
        "watchlist": [str(t).strip() for t in watchlist if str(t).strip()],
        "capital_inr": capital_inr,
        "max_net_risk_inr": max_net_risk_inr,
        "broker": broker,
        "optional_levels": optional_levels,
    }


def fetch_ohlcv(ticker: str, max_retries: int = 3) -> tuple[pd.DataFrame, str]:
    """Fetch 1-year daily OHLCV from Yahoo Finance with retries."""
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            yf_ticker = yf.Ticker(ticker)
            df = yf_ticker.history(period="1y", interval="1d", auto_adjust=True)
            if df is None or df.empty:
                raise YahooFinanceFetchError(f"Empty OHLCV response from Yahoo Finance for {ticker}.")

            required_cols = {"Open", "High", "Low", "Close", "Volume"}
            if not required_cols.issubset(set(df.columns)):
                raise YahooFinanceFetchError(
                    f"Missing OHLCV columns for {ticker}: got {list(df.columns)}."
                )

            df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
            if len(df) < 20:
                raise YahooFinanceFetchError(
                    f"Insufficient trading bars ({len(df)}) for {ticker}; need at least 20."
                )

            last_close = float(df["Close"].iloc[-1])
            if not math.isfinite(last_close) or last_close <= 0:
                raise YahooFinanceFetchError(f"Invalid last close ({last_close}) for {ticker}.")

            display_name = ticker.replace(".NS", "")
            try:
                fast_info = yf_ticker.fast_info
                # fast_info does not always expose shortName; keep lightweight without blocking
                if hasattr(yf_ticker, "info") and isinstance(yf_ticker.info, dict):
                    short_name = yf_ticker.info.get("shortName") or yf_ticker.info.get("longName")
                    if short_name:
                        display_name = str(short_name)
            except Exception:
                pass

            return df, display_name
        except Exception as exc:
            last_err = exc
            if attempt < max_retries:
                time.sleep(1.5 * attempt)

    raise YahooFinanceFetchError(
        f"Failed to fetch Yahoo Finance data for {ticker} after {max_retries} attempts: {last_err}"
    )


def _wilder_rsi(close: pd.Series, period: int = 14) -> float:
    """Compute Wilder's RSI(14) deterministically."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    if len(close) <= period:
        avg_gain = gain.mean()
        avg_loss = loss.mean()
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
    """Compute deterministic daily technical indicators from 1-year OHLCV."""
    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    volume = df["Volume"].astype(float)

    last_close = round(float(close.iloc[-1]), 2)
    prev_close = round(float(close.iloc[-2]), 2) if len(close) >= 2 else last_close
    day_change = round(last_close - prev_close, 2)
    day_change_pct = round((day_change / prev_close) * 100.0, 2) if prev_close > 0 else 0.0

    high_52w = round(float(high.max()), 2)
    low_52w = round(float(low.min()), 2)

    ema_20 = round(float(close.ewm(span=20, adjust=False).mean().iloc[-1]), 2)
    sma_50 = round(
        float(close.rolling(window=min(50, len(close))).mean().iloc[-1]),
        2,
    )
    sma_200 = (
        round(float(close.rolling(window=200).mean().iloc[-1]), 2)
        if len(close) >= 200
        else None
    )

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
    candle_date = last_idx.strftime("%Y-%m-%d") if hasattr(last_idx, "strftime") else str(last_idx)[:10]

    return {
        "candle_date": candle_date,
        "last_close": last_close,
        "prev_close": prev_close,
        "day_change": day_change,
        "day_change_pct": day_change_pct,
        "high_52w": high_52w,
        "low_52w": low_52w,
        "ema_20": ema_20,
        "sma_50": sma_50,
        "sma_200": sma_200,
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


def _override(overrides: dict[str, Any], key: str) -> float | None:
    """Extract a positive numeric override if present and non-null."""
    val = overrides.get(key)
    if val is None or val == "":
        return None
    num = float(val)
    return round_tick(num) if math.isfinite(num) and num > 0 else None


def compute_trade_levels(
    indicators: dict[str, Any],
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute structural S/R lines and ordered trade setup levels."""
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

    # Key S/R lines (respecting manual overrides)
    man_ds = _override(ovr, "daily_support")
    man_ws = _override(ovr, "weekly_support")
    man_ms = _override(ovr, "monthly_support")
    man_dr = _override(ovr, "daily_resistance")
    man_wr = _override(ovr, "weekly_resistance")
    man_mr = _override(ovr, "monthly_resistance")

    daily_support = man_ds or round_tick(
        max(0.05, min(close - 0.25 * atr, max(sw_l20, ema_20 - 0.25 * atr)))
    )
    weekly_support = man_ws or round_tick(
        max(0.05, min(daily_support - 0.25 * atr, max(sw_l60, sma_50 - 0.5 * atr)))
    )
    monthly_support = man_ms or round_tick(
        max(0.05, sma_200 if (sma_200 is not None and sma_200 < weekly_support) else low_52w)
    )

    daily_resistance = man_dr or round_tick(max(sw_h20, close + 0.35 * atr))
    weekly_resistance = man_wr or round_tick(max(sw_h60, daily_resistance + 0.5 * atr))
    monthly_resistance = man_mr or round_tick(max(high_52w, weekly_resistance + 0.5 * atr))

    # Entry 1 (Dip / Support)
    man_e1 = _override(ovr, "entry_1")
    if man_e1 is not None:
        entry_1 = man_e1
    elif man_ds is not None and man_ds <= close * 1.005:
        entry_1 = man_ds
    else:
        dip_candidate = max(daily_support, min(ema_20, close - 0.5 * atr))
        if dip_candidate > close * 1.002:
            dip_candidate = close - 0.4 * atr
        entry_1 = round_tick(max(0.05, min(dip_candidate, close)))

    # Entry 2 (Breakout Trigger)
    man_e2 = _override(ovr, "entry_2")
    if man_e2 is not None:
        entry_2 = man_e2
    elif man_dr is not None and man_dr > entry_1 + 0.5 * atr:
        entry_2 = round_tick(man_dr + 0.05)
    else:
        breakout_candidate = max(daily_resistance + 0.05, close + 0.4 * atr, entry_1 + 1.0 * atr)
        entry_2 = round_tick(breakout_candidate)
    if entry_2 <= entry_1:
        entry_2 = round_tick(entry_1 + max(0.5 * atr, 0.10))

    # SL 1 (Initial Stop Loss below Entry 1)
    man_sl1 = _override(ovr, "sl_1")
    if man_sl1 is not None:
        sl_1 = man_sl1
    else:
        structural_sl = daily_support - 0.4 * atr
        atr_floor = entry_1 - 2.0 * atr
        atr_cap = entry_1 - 1.15 * atr
        sl_candidate = min(atr_cap, max(atr_floor, structural_sl))
        sl_1 = round_tick(max(0.05, sl_candidate))
    if sl_1 >= entry_1:
        sl_1 = round_tick(max(0.05, entry_1 - max(atr, 0.10)))

    # SL 2 (Trailing Stop Loss after Entry 2 fills)
    man_sl2 = _override(ovr, "sl_2")
    if man_sl2 is not None:
        sl_2 = man_sl2
    else:
        # Trail above SL 1 near Entry 1 / breakout base while leaving room below Entry 2
        trail_target = max(sl_1 + 0.4 * (entry_2 - sl_1), min(entry_1, entry_2 - 1.25 * atr))
        trail_target = min(trail_target, entry_2 - 0.65 * atr)
        sl_2 = round_tick(max(sl_1 + 0.05, trail_target))
    if sl_2 <= sl_1:
        sl_2 = round_tick(sl_1 + 0.05)
    if sl_2 >= entry_2:
        sl_2 = round_tick(max(sl_1 + 0.05, entry_2 - max(0.5 * atr, 0.10)))

    # Target 1 & Target 2 (swing range / ATR extension)
    swing_range = max(entry_2 - entry_1, 1.2 * atr)
    risk_e2 = max(entry_2 - sl_2, atr)

    man_t1 = _override(ovr, "target_1")
    if man_t1 is not None:
        target_1 = man_t1
    else:
        t1_cand = max(entry_2 + 1.5 * atr, entry_2 + 0.85 * swing_range)
        if weekly_resistance > entry_2 + 0.75 * atr and weekly_resistance < entry_2 + 3.0 * atr:
            t1_cand = max(t1_cand, weekly_resistance)
        target_1 = round_tick(t1_cand)
    if target_1 <= entry_2:
        target_1 = round_tick(entry_2 + max(atr, 0.15))

    man_t2 = _override(ovr, "target_2")
    if man_t2 is not None:
        target_2 = man_t2
        # If user set target_2 manually without setting target_1, keep target_1 strictly below target_2
        if man_t1 is None and target_1 >= target_2:
            target_1 = round_tick(max(entry_2 + 0.05, target_2 - max(atr, 0.15)))
            if target_1 >= target_2:
                target_1 = round_tick(max(0.05, target_2 - 0.05))
    else:
        t2_cand = max(target_1 + 1.5 * atr, entry_2 + 2.2 * risk_e2, entry_2 + 1.6 * swing_range)
        if monthly_resistance > target_1 + 0.5 * atr and monthly_resistance < target_1 + 4.0 * atr:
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
    """Calculate exact Indian NSE equity delivery transaction charges.

    - Zerodha: ₹0 brokerage, ₹15.34 DP per sell day
    - Upstox: ₹20 per executed order, ₹23.60 DP per sell day
    - Statutory: 0.1% STT buy & sell, 0.015% stamp duty on buy,
      0.00297% NSE txn charge, 0.0001% SEBI charge, 18% GST on (brokerage+NSE+SEBI).
    """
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
    """Compute exact stopped-out and target-hit P&L for Two-Tranche sizing."""
    e1, e2 = levels["entry_1"], levels["entry_2"]
    sl1, sl2 = levels["sl_1"], levels["sl_2"]
    t1, t2 = levels["target_1"], levels["target_2"]
    total_qty = qty_1 + qty_2

    # Scenario A: Only Tranche 1 fills, then hits SL 1
    charges_a = calculate_delivery_charges([(qty_1, e1)], [(qty_1, sl1)], broker, sell_days=1)
    gross_pnl_a = qty_1 * (sl1 - e1)
    net_pnl_a = gross_pnl_a - charges_a["total_charges"]

    # Scenario B: Both tranches fill (if qty_2 > 0), then hits SL 2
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

    # Worst-case stopped-out branch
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

    # Target-hit scenario: exit full position at Target 2 (final OCO target)
    buys_full = [(qty_1, e1)] + ([(qty_2, e2)] if qty_2 > 0 else [])
    target_charges = calculate_delivery_charges(buys_full, [(total_qty, t2)], broker, sell_days=1)
    target_gross_pnl = qty_1 * (t2 - e1) + qty_2 * (t2 - e2)
    target_net_pnl = target_gross_pnl - target_charges["total_charges"]

    # Target 1 benchmark (if exited at T1)
    t1_charges = calculate_delivery_charges(buys_full, [(total_qty, t1)], broker, sell_days=1)
    t1_net_pnl = (qty_1 * (t1 - e1) + qty_2 * (t1 - e2)) - t1_charges["total_charges"]

    capital_deployed = round(qty_1 * e1 + qty_2 * e2, 2)
    avg_entry = round(capital_deployed / total_qty, 2) if total_qty > 0 else 0.0
    rr_ratio = (
        round(target_net_pnl / worst_case_net_loss, 2)
        if worst_case_net_loss > 0
        else 0.0
    )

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
    """Compute exact stopped-out and target-hit P&L for a single-entry style."""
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

    # 1. Two-Tranche Sizing (Qty 1 @ Entry 1, Qty 2 @ Entry 2)
    max_q1 = int(capital_inr // e1) if e1 > 0 else 0
    best_pair: tuple[int, int] = (0, 0)
    best_eval: dict[str, Any] | None = None

    # Prefer balanced 2-tranche split (q1 >= 1, q2 >= 1) when feasible
    best_score: tuple[int, int, int, int] = (-1, -1, -1, -10**9)
    for q1 in range(1, max_q1 + 1):
        rem_cap = capital_inr - q1 * e1
        max_q2 = int(rem_cap // e2) if e2 > 0 else 0
        for q2 in range(0, max_q2 + 1):
            ev = _evaluate_two_tranche_scenario(q1, q2, levels, broker)
            if ev["capital_deployed"] <= capital_inr and ev["worst_case_net_loss"] <= max_net_risk_inr:
                has_both = 1 if q2 >= 1 else 0
                total_q = q1 + q2
                is_balanced = 1 if (has_both and min(q1, q2) >= max(1, int(0.35 * total_q))) else 0
                balance_score = -abs(q1 - q2)
                score = (is_balanced, has_both, total_q, balance_score)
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

    # 2. Single-Shot Dip Sizing (Qty @ Entry 1, SL 1)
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

    # 3. Pure Breakout Sizing (Qty @ Entry 2, SL 2)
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


def _gtt_buy_pair(price: float, slippage_pct: float = 0.0025) -> dict[str, float]:
    """Buy GTT: Limit strictly above Trigger."""
    trigger = round_tick(price)
    buffer = max(NSE_TICK_SIZE, round_tick(trigger * slippage_pct))
    limit = round_tick(trigger + buffer)
    return {"trigger": trigger, "limit": limit}


def _gtt_sell_pair(price: float, slippage_pct: float = 0.0025) -> dict[str, float]:
    """Sell GTT: Limit strictly below Trigger."""
    trigger = round_tick(price)
    buffer = max(NSE_TICK_SIZE, round_tick(trigger * slippage_pct))
    limit = round_tick(max(NSE_TICK_SIZE, trigger - buffer))
    return {"trigger": trigger, "limit": limit}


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
        "entry_1": {
            "title": "Entry 1 — Dip Buy GTT",
            "side": "BUY",
            "qty": qty_1,
            **entry_1_gtt,
        },
        "sl_1": {
            "title": "SL 1 — Initial Stop GTT",
            "side": "SELL",
            "qty": qty_1,
            **sl_1_gtt,
        },
        "entry_2": {
            "title": "Entry 2 — Breakout Buy GTT",
            "side": "BUY",
            "qty": qty_2,
            **entry_2_gtt,
        },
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


def _fallback_qualitative(
    ticker: str,
    indicators: dict[str, Any],
    levels: dict[str, Any],
    sizing: dict[str, Any],
    reason: str,
) -> dict[str, Any]:
    """Deterministic fallback only if --skip-ai is explicitly requested."""
    close = indicators["last_close"]
    ema_20 = indicators["ema_20"]
    rsi_14 = indicators["rsi_14"]
    vol_ratio = indicators["volume_vs_20d_avg"]
    e1, e2 = levels["entry_1"], levels["entry_2"]

    if sizing["two_tranche"]["total_qty"] == 0 and sizing["single_shot_dip"]["qty"] == 0:
        verdict = "AVOID"
    elif close <= e1 * 1.012 and rsi_14 >= 40:
        verdict = "READY NOW"
    elif close >= e2 * 0.99 and vol_ratio >= 1.1:
        verdict = "WAIT FOR BREAKOUT"
    else:
        verdict = "WAIT FOR PULLBACK"

    return {
        "readiness_verdict": verdict,
        "technical_rationale": [
            f"Close ₹{close:,.2f} trades {'above' if close >= ema_20 else 'below'} 20 EMA (₹{ema_20:,.2f}) with RSI(14) at {rsi_14}.",
            f"Volume is {vol_ratio}x the 20-day average; key dip zone sits near ₹{e1:,.2f} with breakout trigger at ₹{e2:,.2f}.",
        ],
        "time_stop_and_rejection_rule": f"Exit if price fails to progress toward Target 1 within 10 trading days, or closes decisively below SL 1 (₹{levels['sl_1']:,.2f}) on >1.2x volume. ({reason})",
        "execution_style_outlook": {
            "two_tranche": {
                "win_rate_band": "48%–56%",
                "primary_failure_mode": "Sharp gap-down below SL 1 before Entry 2 triggers, or false breakout reversal back to SL 2.",
            },
            "single_shot_dip": {
                "win_rate_band": "45%–53%",
                "primary_failure_mode": "Support fails to hold during broader market weakness, stopping out full size at SL 1.",
            },
            "pure_breakout": {
                "win_rate_band": "42%–50%",
                "primary_failure_mode": "Low-volume bull trap above Entry 2 that fades back inside the 20-day range.",
            },
        },
    }


def generate_qualitative_analysis(
    ticker: str,
    display_name: str,
    indicators: dict[str, Any],
    levels: dict[str, Any],
    sizing: dict[str, Any],
    broker: str,
    max_net_risk_inr: float,
    skip_ai: bool = False,
) -> dict[str, Any]:
    """Call gemini-4-hydrogen with structured JSON output for qualitative fields only."""
    if skip_ai:
        return _fallback_qualitative(ticker, indicators, levels, sizing, "AI skipped via --skip-ai")

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY environment variable is not set. "
            "Export GEMINI_API_KEY or pass --skip-ai for offline quant testing."
        )

    from google import genai  # imported here so offline quant tests work without network/key

    client = genai.Client(api_key=api_key)

    quant_context = {
        "ticker": ticker,
        "name": display_name,
        "broker": broker,
        "max_net_risk_inr": max_net_risk_inr,
        "indicators": {
            "last_close": indicators["last_close"],
            "day_change_pct": indicators["day_change_pct"],
            "high_52w": indicators["high_52w"],
            "low_52w": indicators["low_52w"],
            "ema_20": indicators["ema_20"],
            "sma_50": indicators["sma_50"],
            "sma_200": indicators["sma_200"],
            "rsi_14": indicators["rsi_14"],
            "atr_14": indicators["atr_14"],
            "atr_pct": indicators["atr_pct"],
            "volume_vs_20d_avg": indicators["volume_vs_20d_avg"],
        },
        "setup_levels": levels,
        "sizing_summary": {
            "two_tranche_qty": [sizing["two_tranche"]["qty_1"], sizing["two_tranche"]["qty_2"]],
            "two_tranche_rr": sizing["two_tranche"]["net_rr_ratio"],
            "single_shot_dip_qty": sizing["single_shot_dip"]["qty"],
            "pure_breakout_qty": sizing["pure_breakout"]["qty"],
        },
    }

    system_instruction = (
        "You are a disciplined NSE equity swing-trading analyst. "
        "All numbers, prices, indicators, and position sizes have already been computed deterministically. "
        "Do NOT alter, recalculate, or invent prices or quantities. "
        "Provide concise, institutional-grade qualitative commentary grounded strictly in the provided data. "
        "Keep bullets crisp (15-25 words each) for mobile screen readability."
    )

    prompt = (
        "Analyze this NSE daily swing trade setup and return the structured qualitative assessment.\n\n"
        f"Quant Snapshot:\n{json.dumps(quant_context, indent=2)}\n\n"
        "Verdict guidance:\n"
        "- READY NOW: Price is near Entry 1 support with constructive trend/RSI or actionable entry right now and Qty > 0.\n"
        "- WAIT FOR PULLBACK: Price is extended above Entry 1 / EMA 20 and hasn't broken Entry 2 with volume.\n"
        "- WAIT FOR BREAKOUT: Price is consolidating near Entry 2 resistance awaiting volume confirmation.\n"
        "- AVOID: Broken trend (below 50/200 SMA with weak RSI), poor risk/reward, or 0 affordable shares under capital/risk cap."
    )

    last_err: Exception | None = None
    for attempt in range(1, 4):
        try:
            interaction = client.interactions.create(
                model=GEMINI_MODEL,
                input=prompt,
                system_instruction=system_instruction,
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": StockQualitativeAnalysis.model_json_schema(),
                },
                generation_config={"temperature": 0.2, "thinking_level": "low"},
                store=False,
            )
            parsed = StockQualitativeAnalysis.model_validate_json(interaction.output_text)
            data = parsed.model_dump()
            # Enforce exact 2 bullets defensively
            data["technical_rationale"] = list(data["technical_rationale"])[:2]
            return data
        except Exception as exc:
            last_err = exc
            if attempt < 3:
                time.sleep(2.0 * attempt)

    raise RuntimeError(f"Gemini API call failed for {ticker} after 3 attempts: {last_err}")


def run_pipeline(
    config_path: Path = DEFAULT_CONFIG_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    skip_ai: bool = False,
) -> dict[str, Any]:
    """Run the full deterministic quant + Gemini qualitative pipeline."""
    cfg = load_config(config_path)
    capital_inr = cfg["capital_inr"]
    max_net_risk_inr = cfg["max_net_risk_inr"]
    broker = cfg["broker"]
    optional_levels = cfg["optional_levels"]

    # Step 1: Fetch all OHLCV first so any Yahoo Finance error aborts BEFORE overwriting output
    fetched: list[tuple[str, pd.DataFrame, str]] = []
    for ticker in cfg["watchlist"]:
        print(f"Fetching 1y OHLCV for {ticker}...", flush=True)
        df, display_name = fetch_ohlcv(ticker)
        fetched.append((ticker, df, display_name))

    # Step 2: Deterministic quant + Gemini qualitative per stock
    stocks_payload: list[dict[str, Any]] = []
    for ticker, df, display_name in fetched:
        print(f"Computing quant levels & calling {GEMINI_MODEL} for {ticker}...", flush=True)
        indicators = compute_indicators(df)
        overrides = optional_levels.get(ticker, {})
        levels = compute_trade_levels(indicators, overrides=overrides)
        sizing = compute_position_sizing(levels, capital_inr, max_net_risk_inr, broker)
        gtt_orders = compute_gtt_orders(levels, sizing)

        qualitative = generate_qualitative_analysis(
            ticker=ticker,
            display_name=display_name,
            indicators=indicators,
            levels=levels,
            sizing=sizing,
            broker=broker,
            max_net_risk_inr=max_net_risk_inr,
            skip_ai=skip_ai,
        )

        stocks_payload.append(
            {
                "ticker": ticker,
                "symbol": ticker.replace(".NS", ""),
                "name": display_name,
                "indicators": indicators,
                "levels": levels,
                "sizing": sizing,
                "gtt_orders": gtt_orders,
                "ai_analysis": qualitative,
            }
        )

    now_ist = datetime.now(IST)
    payload = {
        "meta": {
            "generated_at_ist": now_ist.strftime("%d %b %Y, %I:%M %p IST"),
            "generated_at_iso": now_ist.isoformat(timespec="seconds"),
            "model": GEMINI_MODEL if not skip_ai else "deterministic-skip-ai",
            "capital_inr": capital_inr,
            "max_net_risk_inr": max_net_risk_inr,
            "broker": broker,
            "broker_fees": BROKER_FEE_CONFIG,
            "watchlist": cfg["watchlist"],
        },
        "stocks": stocks_payload,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    tmp_path.replace(output_path)

    return payload


def load_dotenv_if_present(env_path: Path = ROOT_DIR / ".env") -> None:
    """Load key=value pairs from .env if present without overriding existing env vars."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def main() -> int:
    load_dotenv_if_present()
    parser = argparse.ArgumentParser(description="Update NSE Swing Trade Dashboard signals.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to config.json")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Path to swing_plan.json")
    parser.add_argument(
        "--skip-ai",
        action="store_true",
        help="Skip Gemini API calls and use deterministic placeholder qualitative text (for offline testing).",
    )
    args = parser.parse_args()

    try:
        payload = run_pipeline(config_path=args.config, output_path=args.output, skip_ai=args.skip_ai)
        print(
            f"[OK] Updated {args.output} with {len(payload['stocks'])} stocks at "
            f"{payload['meta']['generated_at_ist']}"
        )
        return 0
    except YahooFinanceFetchError as exc:
        print(f"[ERROR] Yahoo Finance error — skipped overwriting {args.output}: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[ERROR] Signal update failed — skipped overwriting {args.output}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
