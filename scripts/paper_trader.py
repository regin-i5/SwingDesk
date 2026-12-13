#!/usr/bin/env python3
"""Hourly Paper Trading Engine & Broker-Style Order Ledger.

Reads docs/data/swing_plan.json (read-only), config.json (read-only), and
data/paper_funds.json, replays completed intraday 5m candles via MarketDataProvider,
enforces capital & max_parallel_trades gating, manages Tranche 1/2 entries,
trailing SL, 7-session time-stop, Indian equity delivery charges, and writes
docs/data/paper_portfolio.json + mirrors docs/data/paper_funds.json.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from datetime import datetime, time as dt_time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

try:
    from scripts.market_data_provider import MarketDataError, MarketDataProvider, get_market_data_provider
    from scripts.trade_logger import DEFAULT_EXECUTION_LOGS_PATH, DEFAULT_LOGS_DIR, TradeRunLogger
except ImportError:
    from market_data_provider import MarketDataError, MarketDataProvider, get_market_data_provider
    from trade_logger import DEFAULT_EXECUTION_LOGS_PATH, DEFAULT_LOGS_DIR, TradeRunLogger

IST = ZoneInfo("Asia/Kolkata")
NSE_TICK_SIZE = 0.05

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SWING_PLAN_PATH = ROOT_DIR / "docs" / "data" / "swing_plan.json"
DEFAULT_CONFIG_PATH = ROOT_DIR / "config.json"
DEFAULT_FUNDS_PATH = ROOT_DIR / "data" / "paper_funds.json"
DEFAULT_DOCS_FUNDS_PATH = ROOT_DIR / "docs" / "data" / "paper_funds.json"
DEFAULT_PORTFOLIO_PATH = ROOT_DIR / "docs" / "data" / "paper_portfolio.json"

BROKER_FEE_CONFIG: dict[str, dict[str, float]] = {
    "Zerodha": {"brokerage_per_order": 0.0, "dp_per_sell_day": 15.34},
    "Upstox": {"brokerage_per_order": 20.0, "dp_per_sell_day": 23.60},
}

EXECUTED_ACTIONS = {
    "BUY_T1",
    "BUY_T2",
    "MODIFY_SL_TO_SL2",
    "SELL_SL1",
    "SELL_SL2",
    "SELL_TARGET2",
    "SELL_TIMESTOP",
}
REJECTED_ACTIONS = {
    "REJECTED_INSUFFICIENT_FUNDS",
    "REJECTED_MAX_PARALLEL_TRADES",
    "REJECTED_T2_INSUFFICIENT_FUNDS",
}


def round_tick(price: float, tick: float = NSE_TICK_SIZE) -> float:
    return round(round(price / tick) * tick, 2)


def normalize_broker(broker: str) -> str:
    cleaned = str(broker).strip().lower()
    if cleaned == "upstox":
        return "Upstox"
    return "Zerodha"


def calculate_delivery_charges(
    buy_orders: list[tuple[int, float]],
    sell_orders: list[tuple[int, float]],
    broker: str,
    sell_days: int = 1,
) -> dict[str, float]:
    """Exact Indian NSE equity delivery transaction charges (Zerodha / Upstox)."""
    broker_norm = normalize_broker(broker)
    fee_cfg = BROKER_FEE_CONFIG[broker_norm]
    active_buys = [(int(q), float(p)) for q, p in buy_orders if q > 0 and p > 0]
    active_sells = [(int(q), float(p)) for q, p in sell_orders if q > 0 and p > 0]

    buy_value = sum(q * p for q, p in active_buys)
    sell_value = sum(q * p for q, p in active_sells)
    turnover = buy_value + sell_value
    if turnover <= 0:
        return {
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
    exchange_sebi = (0.0000297 + 0.000001) * turnover
    gst = 0.18 * (brokerage + exchange_sebi)
    dp_charge = (fee_cfg["dp_per_sell_day"] * max(1, sell_days)) if sell_value > 0 else 0.0
    total = brokerage + stt + stamp_duty + exchange_sebi + gst + dp_charge

    return {
        "brokerage": round(brokerage, 2),
        "stt": round(stt, 2),
        "stamp_duty": round(stamp_duty, 2),
        "exchange_sebi": round(exchange_sebi, 2),
        "gst": round(gst, 2),
        "dp_charge": round(dp_charge, 2),
        "total_charges": round(total, 2),
    }


def load_json_safe(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return default
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _init_empty_portfolio() -> dict[str, Any]:
    return {
        "meta": {
            "last_refreshed_ist": "",
            "last_refreshed_iso": "",
            "next_order_seq": 1,
        },
        "funds_summary": {},
        "profits_summary": {},
        "scanner_rules": {},
        "monitoring_bucket": [],
        "closed_trades": [],
        "order_history": [],
        "strategy_stats": {},
    }


def _next_order_id(portfolio: dict[str, Any]) -> str:
    seq = int(portfolio["meta"].get("next_order_seq", 1))
    portfolio["meta"]["next_order_seq"] = seq + 1
    return f"PT-{seq:05d}"


def _log_order(
    portfolio: dict[str, Any],
    timestamp_ist: str,
    symbol: str,
    action: str,
    qty: int,
    price: float,
    charges_inr: float = 0.0,
    pnl_inr: float | None = None,
    notes: str = "",
) -> None:
    portfolio["order_history"].append(
        {
            "order_id": _next_order_id(portfolio),
            "timestamp_ist": timestamp_ist,
            "symbol": symbol,
            "action": action,
            "qty": int(qty),
            "price": round(float(price), 2),
            "charges_inr": round(float(charges_inr), 2),
            "pnl_inr": round(float(pnl_inr), 2) if pnl_inr is not None else None,
            "notes": notes,
        }
    )


def _compute_profits_summary(portfolio: dict[str, Any], funds_cfg: dict[str, Any]) -> dict[str, Any]:
    reinvest = bool(funds_cfg.get("reinvest_realized_pnl", False))
    closed = portfolio["closed_trades"]
    gross_profits = round(sum(float(t["net_pnl_inr"]) for t in closed if float(t.get("net_pnl_inr", 0.0)) > 0), 2)
    gross_losses = round(abs(sum(float(t["net_pnl_inr"]) for t in closed if float(t.get("net_pnl_inr", 0.0)) < 0)), 2)
    net_realized = round(gross_profits - gross_losses, 2)

    if reinvest:
        parked_profits = 0.0
        reinvested_profits = round(max(0.0, net_realized), 2)
    else:
        parked_profits = round(max(0.0, net_realized), 2)
        reinvested_profits = 0.0

    return {
        "gross_profits_inr": gross_profits,
        "gross_losses_inr": gross_losses,
        "net_realized_pnl_inr": net_realized,
        "parked_profits_inr": parked_profits,
        "reinvested_profits_inr": reinvested_profits,
        "reinvest_realized_pnl": reinvest,
    }


def _compute_available_funds(portfolio: dict[str, Any], funds_cfg: dict[str, Any]) -> dict[str, Any]:
    initial = float(funds_cfg.get("initial_funds_inr", 40000.0))
    profits = _compute_profits_summary(portfolio, funds_cfg)
    reinvest = profits["reinvest_realized_pnl"]
    realized_net = profits["net_realized_pnl_inr"]

    open_positions = [
        item for item in portfolio["monitoring_bucket"] if item["status"] in ("OPEN_T1", "OPEN_T1_T2")
    ]
    blocked_margin = sum(float(p.get("blocked_capital_inr", 0.0)) for p in open_positions)
    unrealized_pnl = sum(float(p.get("unrealized_pnl_inr", 0.0)) for p in open_positions)

    # When reinvest is OFF, profits stay isolated in Parked Profits Vault; losses still reduce available margin.
    effective_total = initial + (realized_net if reinvest else min(0.0, realized_net))
    available = round(effective_total - blocked_margin, 2)

    return {
        "initial_funds_inr": round(initial, 2),
        "total_capital_inr": round(effective_total, 2),
        "available_funds_inr": available,
        "available_to_trade_inr": available,
        "blocked_margin_inr": round(blocked_margin, 2),
        "realized_pnl_net_inr": round(realized_net, 2),
        "unrealized_pnl_inr": round(unrealized_pnl, 2),
        "open_positions_count": len(open_positions),
        "max_parallel_trades": int(funds_cfg.get("max_parallel_trades", 4)),
        "reinvest_realized_pnl": reinvest,
    }


def _sync_ready_now_bucket(
    portfolio: dict[str, Any],
    swing_plan: dict[str, Any],
    now_ist: datetime,
) -> None:
    """Add any new READY NOW stock from swing_plan.json into monitoring_bucket."""
    meta = swing_plan.get("meta", {})
    signal_date = str(meta.get("signal_date") or now_ist.strftime("%Y-%m-%d"))
    bucket: list[dict[str, Any]] = portfolio["monitoring_bucket"]

    active_by_symbol = {
        item["symbol"]: item
        for item in bucket
        if item["status"] in ("WAITING_FOR_ENTRY", "OPEN_T1", "OPEN_T1_T2")
    }

    for stock in swing_plan.get("stocks", []):
        ai = stock.get("ai_analysis", {})
        verdict = str(ai.get("verdict") or ai.get("readiness_verdict") or "").upper()
        if verdict != "READY NOW":
            continue

        symbol = str(stock["symbol"])
        ticker = str(stock.get("ticker") or f"{symbol}.NS")
        levels = stock["levels"]
        tt = stock["sizing"]["two_tranche"]
        bo = stock["sizing"].get("pure_breakout", {})
        qty_1 = int(tt.get("qty_1", 0))
        qty_2 = int(tt.get("qty_2", 0))
        bo_qty = int(bo.get("qty", 0))
        if qty_1 <= 0 and bo_qty <= 0:
            continue

        planned_e1 = float(levels["entry_1"])
        planned_e2 = float(levels["entry_2"])
        planned_sl1 = float(levels["sl_1"])
        planned_sl2 = float(levels["sl_2"])
        planned_t1 = float(levels["target_1"])
        planned_t2 = float(levels["target_2"])
        last_close = float(stock["indicators"]["last_close"])

        existing = active_by_symbol.get(symbol)
        if existing is not None:
            # Refresh waiting setup levels if a newer daily scan arrived
            if existing["status"] == "WAITING_FOR_ENTRY" and existing.get("signal_date") != signal_date:
                existing.update(
                    {
                        "signal_date": signal_date,
                        "primary_setup": stock.get("primary_setup", "RETEST"),
                        "entry_1": planned_e1,
                        "entry_2": planned_e2,
                        "sl_1": planned_sl1,
                        "sl_2": planned_sl2,
                        "target_1": planned_t1,
                        "target_2": planned_t2,
                        "qty_1": qty_1,
                        "qty_2": qty_2,
                        "pure_breakout_qty": bo_qty,
                        "ltp": last_close,
                    }
                )
            continue

        new_entry = {
            "symbol": symbol,
            "ticker": ticker,
            "name": stock.get("name", symbol),
            "signal_date": signal_date,
            "queued_at_ist": now_ist.isoformat(timespec="seconds"),
            "status": "WAITING_FOR_ENTRY",
            "primary_setup": stock.get("primary_setup", "RETEST"),
            "entry_1": planned_e1,
            "entry_2": planned_e2,
            "sl_1": planned_sl1,
            "sl_2": planned_sl2,
            "target_1": planned_t1,
            "target_2": planned_t2,
            "qty_1": qty_1,
            "qty_2": qty_2,
            "pure_breakout_qty": bo_qty,
            "filled_qty_1": 0,
            "filled_qty_2": 0,
            "entry_1_fill_price": 0.0,
            "entry_2_fill_price": 0.0,
            "avg_entry_price": 0.0,
            "total_open_qty": 0,
            "blocked_capital_inr": 0.0,
            "active_sl": planned_sl1,
            "ltp": last_close,
            "unrealized_pnl_inr": 0.0,
            "unrealized_pnl_pct": 0.0,
            "entry_date": None,
            "entry_timestamp_ist": None,
            "last_checked_ist": f"{signal_date}T15:30:00+05:30",
            "t2_rejected_date": None,
            "sessions_held": 0,
            "trading_dates_seen": [],
        }
        bucket.append(new_entry)
        active_by_symbol[symbol] = new_entry

        _log_order(
            portfolio=portfolio,
            timestamp_ist=now_ist.isoformat(timespec="seconds"),
            symbol=symbol,
            action="QUEUED_READY_NOW",
            qty=qty_1 if qty_1 > 0 else bo_qty,
            price=planned_e1 if qty_1 > 0 else planned_e2,
            notes=f"Auto-queued from {signal_date} scan ({new_entry['primary_setup']}).",
        )


def _close_position(
    portfolio: dict[str, Any],
    item: dict[str, Any],
    exit_action: str,
    exit_price: float,
    exit_ts: pd.Timestamp,
    broker: str,
    notes: str,
) -> None:
    """Close an open position, compute exact delivery charges, and record in closed_trades."""
    buys: list[tuple[int, float]] = []
    if item["filled_qty_1"] > 0:
        buys.append((item["filled_qty_1"], item["entry_1_fill_price"]))
    if item["filled_qty_2"] > 0:
        buys.append((item["filled_qty_2"], item["entry_2_fill_price"]))

    total_qty = int(item["total_open_qty"])
    sells = [(total_qty, exit_price)]
    charges = calculate_delivery_charges(buys, sells, broker, sell_days=1)

    buy_val = sum(q * p for q, p in buys)
    sell_val = total_qty * exit_price
    gross_pnl = round(sell_val - buy_val, 2)
    net_pnl = round(gross_pnl - charges["total_charges"], 2)

    entry_dt = datetime.strptime(item["entry_date"], "%Y-%m-%d").date() if item.get("entry_date") else exit_ts.date()
    hold_days = max(1, (exit_ts.date() - entry_dt).days or 1)
    planned_risk = max(1.0, total_qty * abs(item["avg_entry_price"] - item["sl_1"]))
    achieved_rr = round(net_pnl / planned_risk, 2)

    _log_order(
        portfolio=portfolio,
        timestamp_ist=exit_ts.isoformat(timespec="seconds"),
        symbol=item["symbol"],
        action=exit_action,
        qty=total_qty,
        price=exit_price,
        charges_inr=charges["total_charges"],
        pnl_inr=net_pnl,
        notes=notes,
    )

    portfolio["closed_trades"].append(
        {
            "symbol": item["symbol"],
            "ticker": item["ticker"],
            "signal_date": item["signal_date"],
            "entry_date": item.get("entry_date"),
            "exit_date": exit_ts.strftime("%Y-%m-%d"),
            "exit_timestamp_ist": exit_ts.isoformat(timespec="seconds"),
            "exit_reason": exit_action,
            "qty": total_qty,
            "avg_entry_price": round(item["avg_entry_price"], 2),
            "exit_price": round(exit_price, 2),
            "gross_pnl_inr": gross_pnl,
            "charges_inr": charges["total_charges"],
            "charges_breakdown": charges,
            "net_pnl_inr": net_pnl,
            "achieved_rr": achieved_rr,
            "hold_days": hold_days,
            "sessions_held": int(item.get("sessions_held", 0)),
        }
    )

    item["status"] = "CLOSED"
    item["blocked_capital_inr"] = 0.0
    item["total_open_qty"] = 0
    item["unrealized_pnl_inr"] = 0.0
    item["unrealized_pnl_pct"] = 0.0
    item["ltp"] = round(exit_price, 2)


def _is_hourly_close_candle(ts: pd.Timestamp, is_last_candle: bool) -> bool:
    """Check if a 5m bar represents an NSE hourly close (10:15..15:15, 15:25) or batch boundary."""
    if ts.minute == 15 and ts.hour in (10, 11, 12, 13, 14, 15):
        return True
    if ts.hour == 15 and ts.minute == 25:
        return True
    return is_last_candle


def _replay_symbol_candles(
    portfolio: dict[str, Any],
    item: dict[str, Any],
    df_5m: pd.DataFrame,
    funds_cfg: dict[str, Any],
    broker: str,
    now_ist: datetime,
) -> None:
    """Replay completed 5m candles strictly after last_checked_ist for one symbol."""
    if df_5m.empty:
        return

    # Only process completed 5m candles (at least 5 mins before now_ist during live hours)
    cutoff_complete = pd.Timestamp(now_ist - timedelta(minutes=5))
    df_completed = df_5m[df_5m.index <= cutoff_complete]
    if df_completed.empty:
        return

    # Always refresh LTP from latest completed candle even if no new replay candles exist
    latest_close = round(float(df_completed["Close"].iloc[-1]), 2)
    item["ltp"] = latest_close

    last_checked_ts = pd.Timestamp(item["last_checked_ist"])
    if last_checked_ts.tzinfo is None:
        last_checked_ts = last_checked_ts.tz_localize(IST)
    else:
        last_checked_ts = last_checked_ts.tz_convert(IST)

    new_candles = df_completed[df_completed.index > last_checked_ts]
    if new_candles.empty:
        if item["status"] in ("OPEN_T1", "OPEN_T1_T2") and item["total_open_qty"] > 0:
            item["unrealized_pnl_inr"] = round((latest_close - item["avg_entry_price"]) * item["total_open_qty"], 2)
            item["unrealized_pnl_pct"] = round(
                ((latest_close - item["avg_entry_price"]) / item["avg_entry_price"]) * 100.0, 2
            )
        return

    n_new = len(new_candles)
    for idx, (ts, row) in enumerate(new_candles.iterrows()):
        if item["status"] not in ("WAITING_FOR_ENTRY", "OPEN_T1", "OPEN_T1_T2"):
            break

        c_open = float(row["Open"])
        c_high = float(row["High"])
        c_low = float(row["Low"])
        c_close = float(row["Close"])
        c_date = ts.strftime("%Y-%m-%d")
        item["ltp"] = round(c_close, 2)
        item["last_checked_ist"] = ts.isoformat(timespec="seconds")

        # Track distinct NSE trading sessions since entry
        if item["status"] in ("OPEN_T1", "OPEN_T1_T2") and item.get("entry_date"):
            seen_dates: list[str] = item.setdefault("trading_dates_seen", [])
            if c_date > item["entry_date"] and c_date not in seen_dates:
                seen_dates.append(c_date)
                item["sessions_held"] = len(seen_dates)

        # 1. WAITING_FOR_ENTRY -> OPEN_T1 (ignore candles before 09:30 IST on entry day)
        if item["status"] == "WAITING_FOR_ENTRY":
            if ts.time() < dt_time(9, 30):
                continue

            triggered_dip = item["qty_1"] > 0 and c_low <= item["entry_1"]
            is_breakout_setup = item.get("primary_setup") == "BREAKOUT" or item["qty_1"] == 0
            triggered_bo = (not triggered_dip) and is_breakout_setup and item["pure_breakout_qty"] > 0 and c_close >= item["entry_2"]

            if not (triggered_dip or triggered_bo):
                continue

            if triggered_dip:
                qty_to_buy = int(item["qty_1"])
                fill_price = round_tick(min(item["entry_1"], c_open)) if c_open <= item["entry_1"] else item["entry_1"]
                new_sl = item["sl_1"]
                trigger_note = f"Dip Entry 1 filled (Low ₹{c_low:,.2f} <= ₹{item['entry_1']:,.2f})."
            else:
                qty_to_buy = int(item["pure_breakout_qty"])
                fill_price = round_tick(c_close)
                new_sl = item["sl_2"]
                item["qty_2"] = 0
                trigger_note = f"Breakout Entry triggered (Close ₹{c_close:,.2f} >= ₹{item['entry_2']:,.2f})."

            funds_snap = _compute_available_funds(portfolio, funds_cfg)
            req_cap = round(qty_to_buy * fill_price, 2)

            if funds_snap["open_positions_count"] >= funds_snap["max_parallel_trades"]:
                _log_order(
                    portfolio=portfolio,
                    timestamp_ist=ts.isoformat(timespec="seconds"),
                    symbol=item["symbol"],
                    action="REJECTED_MAX_PARALLEL_TRADES",
                    qty=qty_to_buy,
                    price=fill_price,
                    notes=(
                        f"Max parallel trades reached ({funds_snap['open_positions_count']}/"
                        f"{funds_snap['max_parallel_trades']}). Required ₹{req_cap:,.2f}."
                    ),
                )
                item["status"] = "REJECTED"
                item["rejection_reason"] = "MAX_PARALLEL_TRADES"
                break

            if funds_snap["available_funds_inr"] < req_cap:
                _log_order(
                    portfolio=portfolio,
                    timestamp_ist=ts.isoformat(timespec="seconds"),
                    symbol=item["symbol"],
                    action="REJECTED_INSUFFICIENT_FUNDS",
                    qty=qty_to_buy,
                    price=fill_price,
                    notes=(
                        f"Insufficient margin: required ₹{req_cap:,.2f}, "
                        f"available ₹{funds_snap['available_funds_inr']:,.2f}."
                    ),
                )
                item["status"] = "REJECTED"
                item["rejection_reason"] = "INSUFFICIENT_FUNDS"
                break

            # Execute BUY_T1
            item["status"] = "OPEN_T1"
            item["filled_qty_1"] = qty_to_buy
            item["entry_1_fill_price"] = fill_price
            item["avg_entry_price"] = fill_price
            item["total_open_qty"] = qty_to_buy
            item["blocked_capital_inr"] = req_cap
            item["active_sl"] = new_sl
            item["entry_date"] = c_date
            item["entry_timestamp_ist"] = ts.isoformat(timespec="seconds")
            item["trading_dates_seen"] = []
            item["sessions_held"] = 0

            _log_order(
                portfolio=portfolio,
                timestamp_ist=ts.isoformat(timespec="seconds"),
                symbol=item["symbol"],
                action="BUY_T1",
                qty=qty_to_buy,
                price=fill_price,
                notes=trigger_note,
            )
            continue

        # 2. OPEN_T1: SL1 -> T2 (if qty_2 == 0) -> Entry 2 scale-in -> 7-Session Time-Stop
        if item["status"] == "OPEN_T1":
            # Conservative SL check first
            if c_low <= item["active_sl"]:
                exit_px = round_tick(min(item["active_sl"], c_open)) if c_open < item["active_sl"] else item["active_sl"]
                _close_position(
                    portfolio=portfolio,
                    item=item,
                    exit_action="SELL_SL1",
                    exit_price=exit_px,
                    exit_ts=ts,
                    broker=broker,
                    notes=f"SL 1 hit (Low ₹{c_low:,.2f} <= ₹{item['active_sl']:,.2f}).",
                )
                break

            # Single-tranche Target 2 check if qty_2 == 0
            if item["qty_2"] == 0 and c_high >= item["target_2"]:
                _close_position(
                    portfolio=portfolio,
                    item=item,
                    exit_action="SELL_TARGET2",
                    exit_price=item["target_2"],
                    exit_ts=ts,
                    broker=broker,
                    notes=f"Target 2 hit (High ₹{c_high:,.2f} >= ₹{item['target_2']:,.2f}).",
                )
                break

            # Tranche 2 Entry on hourly close >= Entry 2
            is_last = idx == (n_new - 1)
            if item["qty_2"] > 0 and _is_hourly_close_candle(ts, is_last) and c_close >= item["entry_2"]:
                if item.get("t2_rejected_date") != c_date:
                    t2_qty = int(item["qty_2"])
                    t2_price = round_tick(c_close)
                    req_t2 = round(t2_qty * t2_price, 2)
                    funds_snap = _compute_available_funds(portfolio, funds_cfg)
                    if funds_snap["available_funds_inr"] >= req_t2:
                        item["filled_qty_2"] = t2_qty
                        item["entry_2_fill_price"] = t2_price
                        item["total_open_qty"] = item["filled_qty_1"] + t2_qty
                        item["blocked_capital_inr"] = round(item["blocked_capital_inr"] + req_t2, 2)
                        item["avg_entry_price"] = round(item["blocked_capital_inr"] / item["total_open_qty"], 2)
                        item["active_sl"] = item["sl_2"]
                        item["status"] = "OPEN_T1_T2"

                        _log_order(
                            portfolio=portfolio,
                            timestamp_ist=ts.isoformat(timespec="seconds"),
                            symbol=item["symbol"],
                            action="BUY_T2",
                            qty=t2_qty,
                            price=t2_price,
                            notes=f"Breakout Entry 2 filled on hourly close ₹{c_close:,.2f} >= ₹{item['entry_2']:,.2f}.",
                        )
                        _log_order(
                            portfolio=portfolio,
                            timestamp_ist=ts.isoformat(timespec="seconds"),
                            symbol=item["symbol"],
                            action="MODIFY_SL_TO_SL2",
                            qty=item["total_open_qty"],
                            price=item["sl_2"],
                            notes=f"Trailed stop from SL 1 (₹{item['sl_1']:,.2f}) to SL 2 (₹{item['sl_2']:,.2f}).",
                        )
                        continue
                    else:
                        item["t2_rejected_date"] = c_date
                        _log_order(
                            portfolio=portfolio,
                            timestamp_ist=ts.isoformat(timespec="seconds"),
                            symbol=item["symbol"],
                            action="REJECTED_T2_INSUFFICIENT_FUNDS",
                            qty=t2_qty,
                            price=t2_price,
                            notes=(
                                f"Entry 2 rejected: required ₹{req_t2:,.2f}, available "
                                f"₹{funds_snap['available_funds_inr']:,.2f}. Keeping T1 with SL 1."
                            ),
                        )

            # 7-Session Time-Stop if 7 trading days pass without Entry 2
            if item.get("sessions_held", 0) >= 7 and (ts.time() >= dt_time(15, 15) or idx == n_new - 1):
                _close_position(
                    portfolio=portfolio,
                    item=item,
                    exit_action="SELL_TIMESTOP",
                    exit_price=round_tick(c_close),
                    exit_ts=ts,
                    broker=broker,
                    notes=f"7-session time-stop triggered ({item['sessions_held']} sessions without Entry 2).",
                )
                break

        # 3. OPEN_T1_T2: Conservative SL2-first tie-breaker vs Target 2
        elif item["status"] == "OPEN_T1_T2":
            if c_low <= item["sl_2"]:
                exit_px = round_tick(min(item["sl_2"], c_open)) if c_open < item["sl_2"] else item["sl_2"]
                _close_position(
                    portfolio=portfolio,
                    item=item,
                    exit_action="SELL_SL2",
                    exit_price=exit_px,
                    exit_ts=ts,
                    broker=broker,
                    notes=f"Trailing SL 2 hit (Low ₹{c_low:,.2f} <= ₹{item['sl_2']:,.2f}).",
                )
                break
            if c_high >= item["target_2"]:
                _close_position(
                    portfolio=portfolio,
                    item=item,
                    exit_action="SELL_TARGET2",
                    exit_price=item["target_2"],
                    exit_ts=ts,
                    broker=broker,
                    notes=f"Target 2 achieved (High ₹{c_high:,.2f} >= ₹{item['target_2']:,.2f}).",
                )
                break

    # Final unrealized P&L refresh if still open
    if item["status"] in ("OPEN_T1", "OPEN_T1_T2") and item["total_open_qty"] > 0:
        item["unrealized_pnl_inr"] = round((item["ltp"] - item["avg_entry_price"]) * item["total_open_qty"], 2)
        item["unrealized_pnl_pct"] = round(
            ((item["ltp"] - item["avg_entry_price"]) / item["avg_entry_price"]) * 100.0, 2
        )


def _compute_strategy_stats(portfolio: dict[str, Any], funds_summary: dict[str, float]) -> dict[str, Any]:
    closed = portfolio["closed_trades"]
    orders = portfolio["order_history"]

    total_closed = len(closed)
    wins = [t for t in closed if float(t.get("net_pnl_inr", 0.0)) > 0]
    losses = [t for t in closed if float(t.get("net_pnl_inr", 0.0)) <= 0]

    win_rate = round((len(wins) / total_closed) * 100.0, 1) if total_closed > 0 else 0.0
    gross_wins = sum(float(t["net_pnl_inr"]) for t in wins)
    gross_losses = abs(sum(float(t["net_pnl_inr"]) for t in losses))
    if gross_losses > 0:
        profit_factor = round(gross_wins / gross_losses, 2)
    elif gross_wins > 0:
        profit_factor = 99.99
    else:
        profit_factor = 0.0

    avg_rr = round(sum(float(t.get("achieved_rr", 0.0)) for t in closed) / total_closed, 2) if total_closed > 0 else 0.0
    avg_hold = round(sum(float(t.get("hold_days", 0)) for t in closed) / total_closed, 1) if total_closed > 0 else 0.0
    total_charges = round(sum(float(t.get("charges_inr", 0.0)) for t in closed), 2)

    rejected_count = sum(1 for o in orders if o["action"] in REJECTED_ACTIONS)
    executed_count = sum(1 for o in orders if o["action"] in EXECUTED_ACTIONS)

    return {
        "total_closed_trades": total_closed,
        "winning_trades": len(wins),
        "losing_trades": len(losses),
        "win_rate_pct": win_rate,
        "realized_pnl_net_inr": funds_summary["realized_pnl_net_inr"],
        "unrealized_pnl_inr": funds_summary["unrealized_pnl_inr"],
        "avg_rr_achieved": avg_rr,
        "profit_factor": profit_factor,
        "avg_hold_days": avg_hold,
        "total_charges_paid_inr": total_charges,
        "executed_orders_count": executed_count,
        "rejected_orders_count": rejected_count,
    }


def _inspect_candle_window(
    item: dict[str, Any],
    df_5m: pd.DataFrame,
    now_ist: datetime,
) -> dict[str, Any]:
    """Extract window statistics and pre-9:30 / gap-through signals without altering replay logic."""
    if df_5m.empty:
        return {
            "count": 0,
            "range_ist": None,
            "first_candle_ist": None,
            "last_candle_ist": None,
            "window_low": None,
            "window_high": None,
            "closest_low_ts": None,
            "pre930_hit": None,
            "gap_through_hit": None,
        }

    cutoff_complete = pd.Timestamp(now_ist - timedelta(minutes=5))
    df_completed = df_5m[df_5m.index <= cutoff_complete]
    if df_completed.empty:
        return {
            "count": 0,
            "range_ist": None,
            "first_candle_ist": None,
            "last_candle_ist": None,
            "window_low": None,
            "window_high": None,
            "closest_low_ts": None,
            "pre930_hit": None,
            "gap_through_hit": None,
        }

    last_checked_ts = pd.Timestamp(item["last_checked_ist"])
    if last_checked_ts.tzinfo is None:
        last_checked_ts = last_checked_ts.tz_localize(IST)
    else:
        last_checked_ts = last_checked_ts.tz_convert(IST)

    new_candles = df_completed[df_completed.index > last_checked_ts]
    inspect_df = new_candles if not new_candles.empty else df_completed.tail(1)

    first_ts = inspect_df.index[0]
    last_ts = inspect_df.index[-1]
    min_idx = inspect_df["Low"].idxmin()
    window_low = round(float(inspect_df["Low"].min()), 2)
    window_high = round(float(inspect_df["High"].max()), 2)

    pre930_hit: tuple[pd.Timestamp, float] | None = None
    gap_through_hit: tuple[pd.Timestamp, float] | None = None

    if item["status"] == "WAITING_FOR_ENTRY":
        is_bo_setup = item.get("primary_setup") == "BREAKOUT" or item["qty_1"] == 0
        # Check pre-9:30 candles in new_candles (or on current session day)
        today_pre930 = df_completed[
            (df_completed.index > pd.Timestamp(f"{item['signal_date']} 15:30:00", tz=IST))
            & (df_completed.index.date == last_ts.date())
        ]
        pre_source = new_candles if not new_candles.empty else today_pre930
        for ts, row in pre_source.iterrows():
            if ts.time() < dt_time(9, 30):
                if item["qty_1"] > 0 and float(row["Low"]) <= item["entry_1"]:
                    pre930_hit = (ts, round(float(row["Low"]), 2))
                    break
                if is_bo_setup and float(row["Close"]) >= item["entry_2"]:
                    pre930_hit = (ts, round(float(row["Close"]), 2))
                    break
            else:
                c_open = float(row["Open"])
                c_low = float(row["Low"])
                if item["qty_1"] > 0 and c_open > item["entry_2"] * 1.015 and c_low > item["entry_1"]:
                    gap_through_hit = (ts, round(c_open, 2))
                elif item["qty_1"] == 0 and c_open > item["entry_2"] * 1.03 and c_low > item["entry_2"] * 1.015:
                    gap_through_hit = (ts, round(c_open, 2))

    return {
        "count": int(len(new_candles)),
        "range_ist": f"{first_ts.strftime('%H:%M')}..{last_ts.strftime('%H:%M')}" if not new_candles.empty else None,
        "first_candle_ist": first_ts.isoformat(timespec="seconds"),
        "last_candle_ist": last_ts.isoformat(timespec="seconds"),
        "window_low": window_low,
        "window_high": window_high,
        "closest_low_ts": min_idx.strftime("%H:%M IST"),
        "pre930_hit": pre930_hit,
        "gap_through_hit": gap_through_hit,
    }


def _build_stock_evaluation(
    item: dict[str, Any],
    prev_state: str,
    window_info: dict[str, Any],
    emitted_orders: list[dict[str, Any]],
) -> dict[str, Any]:
    """Create a structured per-stock audit record for execution_logs.json."""
    new_state = item["status"]
    ltp = item.get("ltp")
    is_bo_only = item.get("qty_1", 0) == 0 and item.get("pure_breakout_qty", 0) > 0
    target_entry = item["entry_2"] if is_bo_only else (
        item["entry_2"] if prev_state == "OPEN_T1" and item.get("qty_2", 0) > 0 else item["entry_1"]
    )
    active_sl = item.get("active_sl", item.get("sl_1"))
    target_price = item.get("target_2")

    w_low = window_info.get("window_low")
    w_high = window_info.get("window_high")
    ref_price = w_low if (prev_state == "WAITING_FOR_ENTRY" and not is_bo_only and w_low is not None) else ltp
    dist_pct = (
        round(((float(ref_price) - float(target_entry)) / float(target_entry)) * 100.0, 2)
        if ref_price is not None and target_entry
        else None
    )

    candles_checked = {
        "count": window_info["count"],
        "range_ist": window_info["range_ist"],
        "first_candle_ist": window_info["first_candle_ist"],
        "last_candle_ist": window_info["last_candle_ist"],
    }

    base: dict[str, Any] = {
        "symbol": item["symbol"],
        "prev_state": prev_state,
        "new_state": new_state,
        "candles_checked": candles_checked,
        "ltp": ltp,
        "window_low": w_low,
        "window_high": w_high,
        "target_entry": target_entry,
        "active_sl": active_sl,
        "target_price": target_price,
        "distance_to_entry_pct": dist_pct,
    }

    actions_map = {o["action"]: o for o in emitted_orders}

    # Priority 1: Exits
    for exit_act in ("SELL_SL1", "SELL_SL2", "SELL_TARGET2", "SELL_TIMESTOP"):
        if exit_act in actions_map:
            eo = actions_map[exit_act]
            base["outcome"] = "EXIT_HIT"
            base["exit_action"] = exit_act
            base["pnl_inr"] = eo.get("pnl_inr")
            base["charges_inr"] = eo.get("charges_inr")
            base["detail_note"] = (
                f"{exit_act}: Sold {eo['qty']} @ ₹{eo['price']:,.2f} | "
                f"Net P&L ₹{eo.get('pnl_inr', 0):+,.2f} (Charges ₹{eo.get('charges_inr', 0):,.2f})."
            )
            return base

    # Priority 2: Entry 1 hit
    if "BUY_T1" in actions_map:
        bo = actions_map["BUY_T1"]
        base["outcome"] = "ENTRY_HIT"
        base["fill_timestamp_ist"] = bo["timestamp_ist"]
        base["fill_price"] = bo["price"]
        base["qty"] = bo["qty"]
        base["blocked_capital_inr"] = item.get("blocked_capital_inr")
        fill_hhmm = bo["timestamp_ist"][11:16] if len(bo["timestamp_ist"]) >= 16 else bo["timestamp_ist"]
        base["detail_note"] = (
            f"ENTRY_HIT: Bought {bo['qty']} @ ₹{bo['price']:,.2f} at {fill_hhmm} IST "
            f"(Blocked ₹{item.get('blocked_capital_inr', 0):,.2f})."
        )
        return base

    # Priority 3: Rejected Entry 1 (Funds / Max Slots)
    if "REJECTED_INSUFFICIENT_FUNDS" in actions_map:
        ro = actions_map["REJECTED_INSUFFICIENT_FUNDS"]
        base["outcome"] = "ENTRY_MISSED"
        base["miss_reason"] = "MISSED_INSUFFICIENT_FUNDS"
        base["missed_price"] = ro["price"]
        base["missed_timestamp_ist"] = ro["timestamp_ist"]
        base["detail_note"] = f"MISSED (Funds): {ro['notes']}"
        return base

    if "REJECTED_MAX_PARALLEL_TRADES" in actions_map:
        ro = actions_map["REJECTED_MAX_PARALLEL_TRADES"]
        base["outcome"] = "ENTRY_MISSED"
        base["miss_reason"] = "MISSED_MAX_SLOTS"
        base["missed_price"] = ro["price"]
        base["missed_timestamp_ist"] = ro["timestamp_ist"]
        base["detail_note"] = f"MISSED (Max Slots): {ro['notes']}"
        return base

    # Priority 4: T2 Hit / T2 Missed
    if "BUY_T2" in actions_map:
        t2o = actions_map["BUY_T2"]
        base["outcome"] = "T2_HIT"
        base["fill_timestamp_ist"] = t2o["timestamp_ist"]
        base["fill_price"] = t2o["price"]
        base["qty"] = t2o["qty"]
        base["detail_note"] = (
            f"T2_HIT: Added {t2o['qty']} @ ₹{t2o['price']:,.2f}; SL trailed to ₹{item['sl_2']:,.2f}."
        )
        return base

    if "REJECTED_T2_INSUFFICIENT_FUNDS" in actions_map:
        ro = actions_map["REJECTED_T2_INSUFFICIENT_FUNDS"]
        base["outcome"] = "T2_MISSED"
        base["miss_reason"] = "MISSED_INSUFFICIENT_FUNDS"
        base["missed_price"] = ro["price"]
        base["missed_timestamp_ist"] = ro["timestamp_ist"]
        base["detail_note"] = f"T2_MISSED: {ro['notes']}"
        return base

    # Priority 5: Still WAITING_FOR_ENTRY -> Missed (Pre-9:30 / Gap-Through) or Not Hit
    if new_state == "WAITING_FOR_ENTRY":
        if window_info.get("pre930_hit") is not None:
            m_ts, m_px = window_info["pre930_hit"]
            base["outcome"] = "ENTRY_MISSED"
            base["miss_reason"] = "MISSED_PRE_930_FILTER"
            base["missed_price"] = m_px
            base["missed_timestamp_ist"] = m_ts.isoformat(timespec="seconds")
            base["detail_note"] = (
                f"MISSED: Low ₹{m_px:,.2f} hit at {m_ts.strftime('%H:%M')} IST "
                f"(blocked by 09:30 AM entry filter)."
            )
            return base

        if window_info.get("gap_through_hit") is not None:
            g_ts, g_px = window_info["gap_through_hit"]
            base["outcome"] = "ENTRY_MISSED"
            base["miss_reason"] = "MISSED_GAP_THROUGH"
            base["missed_price"] = g_px
            base["missed_timestamp_ist"] = g_ts.isoformat(timespec="seconds")
            base["detail_note"] = (
                f"MISSED: Gapped through to ₹{g_px:,.2f} at {g_ts.strftime('%H:%M')} IST "
                f"without touching Entry (₹{target_entry:,.2f})."
            )
            return base

        base["outcome"] = "ENTRY_NOT_HIT"
        if window_info["count"] == 0:
            gap_str = f" ({dist_pct:+.2f}%)" if dist_pct is not None else ""
            base["detail_note"] = (
                f"No new completed 5m candles since last check; LTP ₹{ltp:,.2f}{gap_str} vs Entry ₹{target_entry:,.2f}."
                if ltp is not None
                else f"No new completed 5m candles since last check vs Entry ₹{target_entry:,.2f}."
            )
        elif w_low is not None and dist_pct is not None:
            base["detail_note"] = (
                f"Low ₹{w_low:,.2f} at {window_info['closest_low_ts']} stayed "
                f"{dist_pct:+.2f}% {'above' if dist_pct >= 0 else 'below'} Entry (₹{target_entry:,.2f})."
            )
        else:
            base["detail_note"] = f"No new completed 5m candles; LTP ₹{ltp} vs Entry ₹{target_entry:,.2f}."
        return base

    # Priority 6: Open position monitored
    unrl = item.get("unrealized_pnl_inr", 0.0)
    unrl_pct = item.get("unrealized_pnl_pct", 0.0)
    dist_sl = round(((ltp - active_sl) / ltp) * 100.0, 2) if ltp and active_sl else None
    dist_tgt = round(((target_price - ltp) / ltp) * 100.0, 2) if ltp and target_price else None
    base["outcome"] = "HOLDING_MONITORED"
    base["unrealized_pnl_inr"] = unrl
    base["unrealized_pnl_pct"] = unrl_pct
    base["distance_to_sl_pct"] = dist_sl
    base["distance_to_target_pct"] = dist_tgt
    base["detail_note"] = (
        f"Holding {item.get('total_open_qty', 0)} qty: LTP ₹{ltp:,.2f} | "
        f"Unrl P&L ₹{unrl:+,.2f} ({unrl_pct:+.2f}%) | SL ₹{active_sl:,.2f} | T2 ₹{target_price:,.2f}."
    )
    return base


def run_paper_trader(
    swing_plan_path: Path = DEFAULT_SWING_PLAN_PATH,
    config_path: Path = DEFAULT_CONFIG_PATH,
    funds_path: Path = DEFAULT_FUNDS_PATH,
    docs_funds_path: Path = DEFAULT_DOCS_FUNDS_PATH,
    portfolio_path: Path = DEFAULT_PORTFOLIO_PATH,
    provider: MarketDataProvider | None = None,
    now_ist: datetime | None = None,
    dry_run: bool = False,
    execution_logs_path: Path = DEFAULT_EXECUTION_LOGS_PATH,
    logs_dir: Path = DEFAULT_LOGS_DIR,
) -> dict[str, Any]:
    """Execute one hourly pass of the Paper Trading Engine with crash-safe structured logging."""
    now = now_ist or datetime.now(IST)
    run_logger = TradeRunLogger(
        started_at_ist=now,
        execution_logs_path=execution_logs_path,
        logs_dir=logs_dir,
        dry_run=dry_run,
    )

    try:
        swing_plan = load_json_safe(swing_plan_path)
        if not swing_plan:
            raise FileNotFoundError(f"Missing {swing_plan_path}; run daily scanner first.")

        cfg = load_json_safe(config_path)
        if not cfg:
            raise FileNotFoundError(f"Missing {config_path}.")

        funds_cfg = load_json_safe(
            funds_path,
            {
                "initial_funds_inr": 40000,
                "max_parallel_trades": 4,
                "data_provider": "yfinance",
                "reinvest_realized_pnl": False,
            },
        )
        broker = normalize_broker(cfg.get("broker", "Zerodha"))
        data_provider_name = str(funds_cfg.get("data_provider", "yfinance")).strip().lower()
        active_provider = provider or get_market_data_provider(data_provider_name)

        existing = load_json_safe(portfolio_path)
        portfolio = copy.deepcopy(existing) if existing else _init_empty_portfolio()

        # Step 1: Auto-bucket sync of READY NOW setups
        _sync_ready_now_bucket(portfolio, swing_plan, now)

        # Step 2: Replay 5m candles for every WAITING_FOR_ENTRY, OPEN_T1, OPEN_T1_T2 item
        for item in portfolio["monitoring_bucket"]:
            if item["status"] not in ("WAITING_FOR_ENTRY", "OPEN_T1", "OPEN_T1_T2"):
                continue

            prev_state = item["status"]
            order_idx_start = len(portfolio["order_history"])
            try:
                df_5m = active_provider.get_intraday_5m(item["ticker"], lookback_days=5)
                window_info = _inspect_candle_window(item, df_5m, now)
                _replay_symbol_candles(portfolio, item, df_5m, funds_cfg, broker, now)
                emitted = [
                    o for o in portfolio["order_history"][order_idx_start:] if o["symbol"] == item["symbol"]
                ]
                run_logger.add_evaluation(_build_stock_evaluation(item, prev_state, window_info, emitted))
            except Exception as exc:
                print(f"[WARN] Market data/evaluation error for {item['symbol']}: {exc}", file=sys.stderr)
                run_logger.add_evaluation(
                    {
                        "symbol": item["symbol"],
                        "prev_state": prev_state,
                        "new_state": item["status"],
                        "candles_checked": {"count": 0, "range_ist": None, "first_candle_ist": None, "last_candle_ist": None},
                        "ltp": item.get("ltp"),
                        "window_low": None,
                        "window_high": None,
                        "target_entry": item.get("entry_1"),
                        "active_sl": item.get("active_sl", item.get("sl_1")),
                        "target_price": item.get("target_2"),
                        "distance_to_entry_pct": None,
                        "outcome": "DATA_FETCH_FAILED",
                        "miss_reason": "MISSED_DATA_ERROR",
                        "detail_note": f"{type(exc).__name__}: {exc}",
                    }
                )
                continue

        # Prune closed/rejected items from active monitoring_bucket
        portfolio["monitoring_bucket"] = [
            item for item in portfolio["monitoring_bucket"] if item["status"] in ("WAITING_FOR_ENTRY", "OPEN_T1", "OPEN_T1_T2")
        ]

        funds_summary = _compute_available_funds(portfolio, funds_cfg)
        profits_summary = _compute_profits_summary(portfolio, funds_cfg)
        strategy_stats = _compute_strategy_stats(portfolio, funds_summary)

        portfolio["meta"]["last_refreshed_ist"] = now.strftime("%d %b %Y, %I:%M %p IST")
        portfolio["meta"]["last_refreshed_iso"] = now.isoformat(timespec="seconds")
        portfolio["funds_summary"] = funds_summary
        portfolio["profits_summary"] = profits_summary
        portfolio["scanner_rules"] = {
            "capital_inr": float(cfg.get("capital_inr", 10000)),
            "max_net_risk_inr": float(cfg.get("max_net_risk_inr", 500)),
            "broker": broker,
            "data_provider": data_provider_name,
        }
        portfolio["strategy_stats"] = strategy_stats

        if not dry_run:
            portfolio_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_p = portfolio_path.with_suffix(".json.tmp")
            with tmp_p.open("w", encoding="utf-8") as fh:
                json.dump(portfolio, fh, indent=2, ensure_ascii=False)
            tmp_p.replace(portfolio_path)

            docs_funds_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_f = docs_funds_path.with_suffix(".json.tmp")
            with tmp_f.open("w", encoding="utf-8") as fh:
                json.dump(funds_cfg, fh, indent=2, ensure_ascii=False)
            tmp_f.replace(docs_funds_path)

        return portfolio
    except Exception as exc:
        run_logger.set_fatal_error(exc)
        raise
    finally:
        run_record = run_logger.flush()
        portfolio_ref = locals().get("portfolio")
        if isinstance(portfolio_ref, dict):
            portfolio_ref["last_run_log"] = run_record


def main() -> int:
    parser = argparse.ArgumentParser(description="Run NSE Swing Paper Trading Engine.")
    parser.add_argument("--dry-run", action="store_true", help="Run simulation without writing files.")
    args = parser.parse_args()

    try:
        portfolio = run_paper_trader(dry_run=args.dry_run)
        fs = portfolio["funds_summary"]
        st = portfolio["strategy_stats"]
        prefix = "[DRY-RUN]" if args.dry_run else "[OK]"
        print(
            f"{prefix} Paper Portfolio refreshed at {portfolio['meta']['last_refreshed_ist']} | "
            f"Open: {fs['open_positions_count']}/{fs['max_parallel_trades']} | "
            f"Avail: ₹{fs['available_funds_inr']:,.2f} | "
            f"Orders: {len(portfolio['order_history'])} | Closed: {st['total_closed_trades']}"
        )
        return 0
    except Exception as exc:
        print(f"[ERROR] Paper trader failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
