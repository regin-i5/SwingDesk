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
from datetime import date, datetime, time as dt_time, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

try:
    from scripts.market_data_provider import MarketDataError, MarketDataProvider, get_market_data_provider
    from scripts.trade_logger import DEFAULT_EXECUTION_LOGS_PATH, DEFAULT_LOGS_DIR, TradeRunLogger
    from scripts.trendline_scanner import compute_nifty50_regime_from_df
except ImportError:
    from market_data_provider import MarketDataError, MarketDataProvider, get_market_data_provider
    from trade_logger import DEFAULT_EXECUTION_LOGS_PATH, DEFAULT_LOGS_DIR, TradeRunLogger
    from trendline_scanner import compute_nifty50_regime_from_df

IST = ZoneInfo("Asia/Kolkata")
NSE_TICK_SIZE = 0.05

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SWING_PLAN_PATH = ROOT_DIR / "docs" / "data" / "swing_plan.json"
DEFAULT_CONFIG_PATH = ROOT_DIR / "config.json"
DEFAULT_FUNDS_PATH = ROOT_DIR / "data" / "paper_funds.json"
DEFAULT_DOCS_FUNDS_PATH = ROOT_DIR / "docs" / "data" / "paper_funds.json"
DEFAULT_PORTFOLIO_PATH = ROOT_DIR / "docs" / "data" / "paper_portfolio.json"

BROKER_FEE_CONFIG: dict[str, dict[str, float]] = {
    "Zerodha": {"brokerage_per_order": 0.0, "dp_per_sell_day": 15.34, "intraday_pct": 0.0003},
    "Upstox": {"brokerage_per_order": 20.0, "dp_per_sell_day": 23.60, "intraday_pct": 0.0005},
}

# Clean Nifty 100 symbol -> normalized sector buckets (used for max_per_sector = 2 gating)
NIFTY100_SECTOR_MAP: dict[str, str] = {
    # IT
    "HCLTECH": "IT", "INFY": "IT", "LTM": "IT", "TCS": "IT", "TECHM": "IT", "WIPRO": "IT",
    # AUTO
    "BAJAJ-AUTO": "AUTO", "BOSCHLTD": "AUTO", "EICHERMOT": "AUTO", "HYUNDAI": "AUTO",
    "M&M": "AUTO", "MARUTI": "AUTO", "MOTHERSON": "AUTO", "TMCV": "AUTO", "TMPV": "AUTO", "TVSMOTOR": "AUTO",
    # BANKING
    "AXISBANK": "BANKING", "BANKBARODA": "BANKING", "CANBK": "BANKING", "HDFCBANK": "BANKING",
    "ICICIBANK": "BANKING", "KOTAKBANK": "BANKING", "PNB": "BANKING", "SBIN": "BANKING", "UNIONBANK": "BANKING",
    # FINANCIAL_SERVICES
    "BAJAJFINSV": "FINANCIAL_SERVICES", "BAJAJHLDNG": "FINANCIAL_SERVICES", "BAJFINANCE": "FINANCIAL_SERVICES",
    "BSE": "FINANCIAL_SERVICES", "CHOLAFIN": "FINANCIAL_SERVICES", "HDFCAMC": "FINANCIAL_SERVICES",
    "HDFCLIFE": "FINANCIAL_SERVICES", "IRFC": "FINANCIAL_SERVICES", "JIOFIN": "FINANCIAL_SERVICES",
    "MUTHOOTFIN": "FINANCIAL_SERVICES", "PFC": "FINANCIAL_SERVICES", "SBILIFE": "FINANCIAL_SERVICES",
    "SHRIRAMFIN": "FINANCIAL_SERVICES", "TATACAP": "FINANCIAL_SERVICES",
    # INFRA_CAPITAL_GOODS
    "ABB": "INFRA_CAPITAL_GOODS", "BEL": "INFRA_CAPITAL_GOODS", "CGPOWER": "INFRA_CAPITAL_GOODS",
    "CUMMINSIND": "INFRA_CAPITAL_GOODS", "DLF": "INFRA_CAPITAL_GOODS", "ENRIN": "INFRA_CAPITAL_GOODS",
    "HAL": "INFRA_CAPITAL_GOODS", "LT": "INFRA_CAPITAL_GOODS", "MAZDOCK": "INFRA_CAPITAL_GOODS",
    "POLYCAB": "INFRA_CAPITAL_GOODS", "POWERINDIA": "INFRA_CAPITAL_GOODS", "SIEMENS": "INFRA_CAPITAL_GOODS",
    # OIL_GAS_ENERGY
    "BPCL": "OIL_GAS_ENERGY", "COALINDIA": "OIL_GAS_ENERGY", "GAIL": "OIL_GAS_ENERGY",
    "IOC": "OIL_GAS_ENERGY", "ONGC": "OIL_GAS_ENERGY", "RELIANCE": "OIL_GAS_ENERGY",
    # PHARMA_HEALTHCARE
    "APOLLOHOSP": "PHARMA_HEALTHCARE", "CIPLA": "PHARMA_HEALTHCARE", "DIVISLAB": "PHARMA_HEALTHCARE",
    "DRREDDY": "PHARMA_HEALTHCARE", "MAXHEALTH": "PHARMA_HEALTHCARE", "SUNPHARMA": "PHARMA_HEALTHCARE",
    "TORNTPHARM": "PHARMA_HEALTHCARE", "ZYDUSLIFE": "PHARMA_HEALTHCARE",
    # FMCG
    "BRITANNIA": "FMCG", "GODREJCP": "FMCG", "HINDUNILVR": "FMCG", "ITC": "FMCG",
    "NESTLEIND": "FMCG", "TATACONSUM": "FMCG", "VBL": "FMCG",
    # METALS
    "ADANIENT": "METALS", "HINDALCO": "METALS", "HINDZINC": "METALS", "JINDALSTEL": "METALS",
    "JSWSTEEL": "METALS", "TATASTEEL": "METALS", "VAML": "METALS", "VEDL": "METALS",
    # CHEMICALS
    "PIDILITIND": "CHEMICALS", "SOLARINDS": "CHEMICALS",
    # AVIATION_SERVICES
    "ADANIPORTS": "AVIATION_SERVICES", "DMART": "AVIATION_SERVICES", "ETERNAL": "AVIATION_SERVICES",
    "INDIGO": "AVIATION_SERVICES", "TRENT": "AVIATION_SERVICES",
    # CONSUMER_DURABLES
    "ASIANPAINT": "CONSUMER_DURABLES", "TITAN": "CONSUMER_DURABLES",
    # TELECOM
    "BHARTIARTL": "TELECOM", "IDEA": "TELECOM",
    # POWER
    "ADANIENSOL": "POWER", "ADANIGREEN": "POWER", "ADANIPOWER": "POWER",
    "NTPC": "POWER", "POWERGRID": "POWER", "TATAPOWER": "POWER",
    # CEMENT
    "AMBUJACEM": "CEMENT", "GRASIM": "CEMENT", "ULTRACEMCO": "CEMENT",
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
    "REJECTED_SECTOR_CAP",
    "REJECTED_T2_INSUFFICIENT_FUNDS",
}


def get_symbol_sector(symbol: str, industry_hint: str | None = None) -> str:
    """Resolve normalized sector bucket for a stock symbol."""
    clean = str(symbol).replace(".NS", "").strip().upper()
    if clean in NIFTY100_SECTOR_MAP:
        return NIFTY100_SECTOR_MAP[clean]
    if industry_hint:
        low = industry_hint.lower()
        if "information tech" in low or "software" in low:
            return "IT"
        if "bank" in low:
            return "BANKING"
        if "financial" in low or "insurance" in low:
            return "FINANCIAL_SERVICES"
        if "auto" in low:
            return "AUTO"
        if "capital goods" in low or "construction" in low or "realty" in low:
            return "INFRA_CAPITAL_GOODS"
        if "oil" in low or "gas" in low or "fuel" in low:
            return "OIL_GAS_ENERGY"
        if "health" in low or "pharma" in low:
            return "PHARMA_HEALTHCARE"
        if "fmcg" in low or "consumer goods" in low:
            return "FMCG"
        if "metal" in low or "mining" in low:
            return "METALS"
        if "chemical" in low:
            return "CHEMICALS"
        if "power" in low:
            return "POWER"
        if "telecom" in low:
            return "TELECOM"
    return "OTHER"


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


def calculate_intraday_charges(
    buy_orders: list[tuple[int, float]],
    sell_orders: list[tuple[int, float]],
    broker: str,
) -> dict[str, float]:
    """Indian NSE equity intraday statutory charges (0% DP, 0.025% sell STT, 0.003% buy stamp duty)."""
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

    pct = fee_cfg.get("intraday_pct", 0.0003)
    brokerage = sum(min(20.0, pct * (q * p)) for q, p in [*active_buys, *active_sells])
    stt = 0.00025 * sell_value
    stamp_duty = 0.00003 * buy_value
    exchange_sebi = (0.0000297 + 0.000001) * turnover
    gst = 0.18 * (brokerage + exchange_sebi)
    dp_charge = 0.0
    total = brokerage + stt + stamp_duty + exchange_sebi + gst

    return {
        "brokerage": round(brokerage, 2),
        "stt": round(stt, 2),
        "stamp_duty": round(stamp_duty, 2),
        "exchange_sebi": round(exchange_sebi, 2),
        "gst": round(gst, 2),
        "dp_charge": 0.0,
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
        "session_rejections": {},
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
    ohlc: dict[str, Any] | None = None,
    fill_reason: str | None = None,
    plan_date: str | None = None,
    plan_generated_at: str | None = None,
) -> None:
    entry: dict[str, Any] = {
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
    if ohlc is not None:
        entry["trigger_ohlc"] = ohlc
    if fill_reason is not None:
        entry["fill_reason"] = fill_reason
    if plan_date is not None:
        entry["plan_date"] = plan_date
    if plan_generated_at is not None:
        entry["plan_generated_at"] = plan_generated_at
    portfolio["order_history"].append(entry)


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


def _resolve_market_regime(
    swing_plan: dict[str, Any],
    active_provider: MarketDataProvider | None,
    now_ist: datetime,
) -> dict[str, Any]:
    """Resolve Nifty 50 (^NSEI) regime from live provider when available, else from swing_plan."""
    if active_provider is not None:
        try:
            df_nsei = active_provider.get_daily_ohlcv("^NSEI", period="1y")
            if df_nsei is not None and not df_nsei.empty:
                return compute_nifty50_regime_from_df(df_nsei, now_ist=now_ist)
        except Exception as exc:
            print(f"[WARN] Live ^NSEI regime fetch failed, using swing_plan regime: {exc}", file=sys.stderr)

    plan_regime = swing_plan.get("market_regime") or swing_plan.get("meta", {}).get("market_regime")
    if isinstance(plan_regime, dict) and plan_regime.get("regime"):
        return plan_regime

    return {
        "regime": "BULLISH",
        "nifty_close": None,
        "nifty_ema20": None,
        "nifty_ema50": None,
        "nifty_10d_return_pct": None,
        "effective_max_slots": None,
        "source": "default",
    }


def _compute_available_funds(
    portfolio: dict[str, Any],
    funds_cfg: dict[str, Any],
    market_regime: dict[str, Any] | None = None,
) -> dict[str, Any]:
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

    sector_counts: dict[str, int] = {}
    for p in open_positions:
        sec = p.get("sector") or get_symbol_sector(p["symbol"])
        sector_counts[sec] = sector_counts.get(sec, 0) + 1

    base_max_parallel = int(funds_cfg.get("max_parallel_trades", 3))
    regime_name = str((market_regime or {}).get("regime", "BULLISH")).upper()
    if regime_name == "BEARISH":
        effective_max_parallel = 0
    elif regime_name == "PULLBACK":
        effective_max_parallel = min(2, base_max_parallel)
    else:
        effective_max_parallel = base_max_parallel

    return {
        "initial_funds_inr": round(initial, 2),
        "total_capital_inr": round(effective_total, 2),
        "available_funds_inr": available,
        "available_to_trade_inr": available,
        "blocked_margin_inr": round(blocked_margin, 2),
        "realized_pnl_net_inr": round(realized_net, 2),
        "unrealized_pnl_inr": round(unrealized_pnl, 2),
        "open_positions_count": len(open_positions),
        "max_parallel_trades": base_max_parallel,
        "effective_max_parallel_trades": effective_max_parallel,
        "max_per_sector": int(funds_cfg.get("max_per_sector", 1)),
        "sector_counts": sector_counts,
        "reinvest_realized_pnl": reinvest,
        "market_regime": regime_name,
    }


def _count_trading_weekdays(start_date_str: str | None, end_date: date) -> int:
    """Count weekdays strictly after signal_date up through end_date."""
    if not start_date_str:
        return 0
    try:
        start_dt = datetime.strptime(start_date_str, "%Y-%m-%d").date()
    except ValueError:
        return 0
    if end_date <= start_dt:
        return 0
    days = (end_date - start_dt).days
    return sum(1 for offset in range(1, days + 1) if (start_dt + timedelta(days=offset)).weekday() < 5)


def _sync_ready_now_bucket(
    portfolio: dict[str, Any],
    swing_plan: dict[str, Any],
    now_ist: datetime,
    run_logger: TradeRunLogger | None = None,
) -> None:
    """Reconcile WAITING_FOR_ENTRY against latest swing_plan.json, expire >5d setups, and sync READY NOW."""
    meta = swing_plan.get("meta", {})
    signal_date = str(meta.get("signal_date") or now_ist.strftime("%Y-%m-%d"))
    plan_generated_at = str(meta.get("generated_at_ist") or meta.get("generated_at_iso") or signal_date)
    today_str = now_ist.strftime("%Y-%m-%d")
    today_date = now_ist.date()

    bucket: list[dict[str, Any]] = portfolio["monitoring_bucket"]
    session_rej: dict[str, Any] = portfolio.setdefault("session_rejections", {})
    # Reset session-level rejections from prior trading days cleanly at next day's reconciliation
    for sym in [k for k, v in session_rej.items() if not isinstance(v, dict) or v.get("date") != today_str]:
        del session_rej[sym]

    ready_by_symbol: dict[str, dict[str, Any]] = {}
    for stock in swing_plan.get("stocks", []):
        ai = stock.get("ai_analysis", {})
        verdict = str(ai.get("verdict") or ai.get("readiness_verdict") or "").upper()
        if verdict != "READY NOW":
            continue
        levels = stock["levels"]
        tt = stock["sizing"]["two_tranche"]
        bo = stock["sizing"].get("pure_breakout", {})
        qty_1 = int(tt.get("qty_1", 0))
        qty_2 = int(tt.get("qty_2", 0))
        bo_qty = int(bo.get("qty", 0))
        if qty_1 <= 0 and bo_qty <= 0:
            continue
        sym = str(stock["symbol"])
        ready_by_symbol[sym] = {
            "stock": stock,
            "levels": levels,
            "qty_1": qty_1,
            "qty_2": qty_2,
            "bo_qty": bo_qty,
        }

    # 1. Reconcile existing WAITING_FOR_ENTRY & same-day REJECTED items (never touch OPEN_T1 / OPEN_T1_T2)
    for item in bucket:
        sym = item["symbol"]
        if not item.get("sector"):
            item["sector"] = get_symbol_sector(sym)
        if item["status"] in ("OPEN_T1", "OPEN_T1_T2"):
            continue
        if item["status"] == "REJECTED":
            # Keep same-day REJECTED entries locked out; prior-day REJECTED are pruned next
            if item.get("rejected_date") != today_str:
                item["status"] = "PLAN_PRUNED"
            continue
        if item["status"] != "WAITING_FOR_ENTRY":
            continue

        age_sessions = _count_trading_weekdays(item.get("signal_date"), today_date)
        if age_sessions > 5:
            item["status"] = "EXPIRED"
            note = f"Expired waiting setup after {age_sessions} trading sessions (signal {item.get('signal_date')})."
            _log_order(
                portfolio=portfolio,
                timestamp_ist=now_ist.isoformat(timespec="seconds"),
                symbol=sym,
                action="PLAN_EXPIRED",
                qty=0,
                price=float(item.get("ltp") or item.get("entry_1") or 0.0),
                notes=note,
                plan_date=item.get("signal_date"),
                plan_generated_at=item.get("plan_generated_at"),
            )
            if run_logger is not None:
                run_logger.add_plan_event({"action": "PLAN_EXPIRED", "symbol": sym, "plan_date": item.get("signal_date"), "note": note})
            continue

        latest_info = ready_by_symbol.get(sym)
        if latest_info is None:
            item["status"] = "PLAN_PRUNED"
            note = (
                f"Pruned stale WAITING_FOR_ENTRY (signal {item.get('signal_date')}): "
                f"no longer READY NOW in {signal_date} plan ({plan_generated_at})."
            )
            _log_order(
                portfolio=portfolio,
                timestamp_ist=now_ist.isoformat(timespec="seconds"),
                symbol=sym,
                action="PLAN_PRUNED",
                qty=0,
                price=float(item.get("ltp") or item.get("entry_1") or 0.0),
                notes=note,
                plan_date=item.get("signal_date"),
                plan_generated_at=item.get("plan_generated_at"),
            )
            if run_logger is not None:
                run_logger.add_plan_event({"action": "PLAN_PRUNED", "symbol": sym, "plan_date": item.get("signal_date"), "note": note})
            continue

        # Refresh WAITING_FOR_ENTRY parameters from latest READY NOW plan
        stock = latest_info["stock"]
        levels = latest_info["levels"]
        setup_type = str(stock.get("primary_setup", "RETEST"))
        ind = stock.get("indicators", {}) if isinstance(stock.get("indicators"), dict) else {}
        item.update(
            {
                "signal_date": signal_date,
                "plan_generated_at": plan_generated_at,
                "primary_setup": setup_type,
                "setup_type": setup_type,
                "sector": get_symbol_sector(sym, stock.get("industry")),
                "return_10d_pct": stock.get("return_10d_pct", ind.get("return_10d_pct")),
                "ema_50": stock.get("ema_50", ind.get("ema_50")),
                "rs_outperforms_nifty": stock.get("rs_outperforms_nifty"),
                "pattern_tag": stock.get("pattern_tag", "NONE"),
                "entry_1": float(levels["entry_1"]),
                "entry_2": float(levels["entry_2"]),
                "sl_1": float(levels["sl_1"]),
                "sl_2": float(levels["sl_2"]),
                "active_sl": float(levels["sl_1"]),
                "target_1": float(levels["target_1"]),
                "target_2": float(levels["target_2"]),
                "qty_1": latest_info["qty_1"],
                "qty_2": latest_info["qty_2"],
                "pure_breakout_qty": latest_info["bo_qty"],
            }
        )

    active_by_symbol = {
        item["symbol"]: item
        for item in bucket
        if item["status"] in ("WAITING_FOR_ENTRY", "OPEN_T1", "OPEN_T1_T2")
        or (item["status"] == "REJECTED" and item.get("rejected_date") == today_str)
    }

    # 2. Enqueue new READY NOW stocks not already active or rejected today
    for sym, info in ready_by_symbol.items():
        if sym in active_by_symbol or sym in session_rej:
            continue

        stock = info["stock"]
        ticker = str(stock.get("ticker") or f"{sym}.NS")
        levels = info["levels"]
        qty_1 = info["qty_1"]
        qty_2 = info["qty_2"]
        bo_qty = info["bo_qty"]
        setup_type = str(stock.get("primary_setup", "RETEST"))
        sector = get_symbol_sector(sym, stock.get("industry"))
        planned_e1 = float(levels["entry_1"])
        planned_e2 = float(levels["entry_2"])
        planned_sl1 = float(levels["sl_1"])
        planned_sl2 = float(levels["sl_2"])
        planned_t1 = float(levels["target_1"])
        planned_t2 = float(levels["target_2"])
        last_close = float(stock["indicators"]["last_close"])
        init_watermark = f"{signal_date}T15:30:00+05:30"

        ind = stock.get("indicators", {}) if isinstance(stock.get("indicators"), dict) else {}
        new_entry = {
            "symbol": sym,
            "ticker": ticker,
            "name": stock.get("name", sym),
            "sector": sector,
            "signal_date": signal_date,
            "plan_generated_at": plan_generated_at,
            "queued_at_ist": now_ist.isoformat(timespec="seconds"),
            "status": "WAITING_FOR_ENTRY",
            "primary_setup": setup_type,
            "setup_type": setup_type,
            "return_10d_pct": stock.get("return_10d_pct", ind.get("return_10d_pct")),
            "ema_50": stock.get("ema_50", ind.get("ema_50")),
            "rs_outperforms_nifty": stock.get("rs_outperforms_nifty"),
            "pattern_tag": stock.get("pattern_tag", "NONE"),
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
            "last_checked_ist": init_watermark,
            "last_evaluated_ts": init_watermark,
            "rejected_date": None,
            "gap_down_paused_date": None,
            "dip_touched": False,
            "dip_touched_date": None,
            "dip_failed_date": None,
            "t2_rejected_date": None,
            "sessions_held": 0,
            "trading_dates_seen": [],
        }
        bucket.append(new_entry)
        active_by_symbol[sym] = new_entry

        _log_order(
            portfolio=portfolio,
            timestamp_ist=now_ist.isoformat(timespec="seconds"),
            symbol=sym,
            action="QUEUED_READY_NOW",
            qty=qty_1 if qty_1 > 0 else bo_qty,
            price=planned_e1 if qty_1 > 0 else planned_e2,
            notes=f"Auto-queued from {signal_date} scan ({setup_type}, {sector}, plan {plan_generated_at}).",
            plan_date=signal_date,
            plan_generated_at=plan_generated_at,
        )


def _row_ohlc(row: pd.Series) -> dict[str, Any]:
    return {
        "open": round(float(row["Open"]), 2),
        "high": round(float(row["High"]), 2),
        "low": round(float(row["Low"]), 2),
        "close": round(float(row["Close"]), 2),
        "volume": int(float(row.get("Volume", 0) or 0)),
    }


def _close_position(
    portfolio: dict[str, Any],
    item: dict[str, Any],
    exit_action: str,
    exit_price: float,
    exit_ts: pd.Timestamp,
    broker: str,
    notes: str,
    ohlc: dict[str, Any] | None = None,
    fill_reason: str | None = None,
) -> None:
    """Close an open position with intraday vs delivery charges and record in closed_trades."""
    buys: list[tuple[int, float]] = []
    if item["filled_qty_1"] > 0:
        buys.append((item["filled_qty_1"], item["entry_1_fill_price"]))
    if item["filled_qty_2"] > 0:
        buys.append((item["filled_qty_2"], item["entry_2_fill_price"]))

    total_qty = int(item["total_open_qty"])
    sells = [(total_qty, exit_price)]

    entry_dt = datetime.strptime(item["entry_date"], "%Y-%m-%d").date() if item.get("entry_date") else exit_ts.date()
    exit_dt = exit_ts.date()
    is_intraday = entry_dt == exit_dt

    if is_intraday:
        trade_type = "INTRADAY"
        hold_days = 0
        sessions_held = 0
        item["sessions_held"] = 0
        charges = calculate_intraday_charges(buys, sells, broker)
    else:
        trade_type = "DELIVERY"
        hold_days = max(1, (exit_dt - entry_dt).days)
        sessions_held = max(1, int(item.get("sessions_held", 0)))
        charges = calculate_delivery_charges(buys, sells, broker, sell_days=1)

    buy_val = sum(q * p for q, p in buys)
    sell_val = total_qty * exit_price
    gross_pnl = round(sell_val - buy_val, 2)
    net_pnl = round(gross_pnl - charges["total_charges"], 2)

    # Consistent fill-based risk formula: total_qty * abs(avg_entry_price - sl_1)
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
        ohlc=ohlc,
        fill_reason=fill_reason,
        plan_date=item.get("signal_date"),
        plan_generated_at=item.get("plan_generated_at"),
    )

    portfolio["closed_trades"].append(
        {
            "symbol": item["symbol"],
            "ticker": item["ticker"],
            "sector": item.get("sector") or get_symbol_sector(item["symbol"]),
            "trade_type": trade_type,
            "signal_date": item["signal_date"],
            "entry_date": item.get("entry_date"),
            "exit_date": exit_ts.strftime("%Y-%m-%d"),
            "exit_timestamp_ist": exit_ts.isoformat(timespec="seconds"),
            "exit_reason": exit_action,
            "fill_reason": fill_reason,
            "qty": total_qty,
            "avg_entry_price": round(item["avg_entry_price"], 2),
            "exit_price": round(exit_price, 2),
            "gross_pnl_inr": gross_pnl,
            "charges_inr": charges["total_charges"],
            "charges_breakdown": charges,
            "net_pnl_inr": net_pnl,
            "planned_risk_inr": round(planned_risk, 2),
            "achieved_rr": achieved_rr,
            "rr_formula": "net_pnl / (qty * abs(avg_entry_price - sl_1))",
            "hold_days": hold_days,
            "sessions_held": sessions_held,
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


def _record_session_rejection(
    portfolio: dict[str, Any],
    item: dict[str, Any],
    ts: pd.Timestamp,
    action: str,
    reason_code: str,
    qty: int,
    price: float,
    notes: str,
    ohlc: dict[str, Any],
    fill_reason: str,
) -> None:
    ts_iso = ts.isoformat(timespec="seconds")
    today_str = ts.strftime("%Y-%m-%d")
    _log_order(
        portfolio=portfolio,
        timestamp_ist=ts_iso,
        symbol=item["symbol"],
        action=action,
        qty=qty,
        price=price,
        notes=notes,
        ohlc=ohlc,
        fill_reason=fill_reason,
        plan_date=item.get("signal_date"),
        plan_generated_at=item.get("plan_generated_at"),
    )
    item["status"] = "REJECTED"
    item["rejection_reason"] = reason_code
    item["rejected_date"] = today_str
    item["last_evaluated_ts"] = ts_iso
    portfolio.setdefault("session_rejections", {})[item["symbol"]] = {
        "date": today_str,
        "reason": reason_code,
        "last_evaluated_ts": ts_iso,
    }


def _step_waiting_entry_candle(
    portfolio: dict[str, Any],
    item: dict[str, Any],
    ts: pd.Timestamp,
    row: pd.Series,
    funds_cfg: dict[str, Any],
    blocked_slots_at_ts: int = 0,
    blocked_sector_at_ts: dict[str, int] | None = None,
    funds_cap_at_ts: float | None = None,
    per_sym_gap_events: dict[str, dict[str, Any]] | None = None,
    market_regime: dict[str, Any] | None = None,
) -> None:
    """Process a single 5m candle for a WAITING_FOR_ENTRY item."""
    if item["status"] != "WAITING_FOR_ENTRY":
        return

    ohlc = _row_ohlc(row)
    c_open = ohlc["open"]
    c_high = ohlc["high"]
    c_low = ohlc["low"]
    c_close = ohlc["close"]
    c_date = ts.strftime("%Y-%m-%d")
    ts_iso = ts.isoformat(timespec="seconds")

    item["ltp"] = c_close
    item["last_checked_ist"] = ts_iso
    item["last_evaluated_ts"] = ts_iso

    if item.get("dip_touched_date") and item.get("dip_touched_date") != c_date:
        item["dip_touched"] = False
        item["dip_touched_date"] = None

    if ts.time() < dt_time(9, 30):
        return

    if item.get("dip_failed_date") == c_date:
        return

    triggered_dip = item["qty_1"] > 0 and c_low <= item["entry_1"]
    is_breakout_setup = item.get("primary_setup") == "BREAKOUT" or item["qty_1"] == 0
    is_top_35_green = (c_close > c_open) and (
        c_high <= c_low or (c_close - c_low) >= 0.65 * (c_high - c_low) - 1e-9
    )
    triggered_bo = (
        (not triggered_dip)
        and is_breakout_setup
        and item["pure_breakout_qty"] > 0
        and ts.time() >= dt_time(10, 0)
        and c_close >= item["entry_2"]
        and is_top_35_green
    )

    is_dip_followup = bool(item.get("dip_touched") and item.get("dip_touched_date") == c_date and item["qty_1"] > 0)

    if not (triggered_dip or is_dip_followup or triggered_bo):
        return

    is_dip_fill = False
    if is_dip_followup:
        if c_low <= item["sl_1"]:
            item["dip_failed_date"] = c_date
            item["dip_touched"] = False
            item["dip_touched_date"] = None
            fail_note = (
                f"Dip bounce aborted: Low ₹{c_low:,.2f} pierced SL 1 (₹{item['sl_1']:,.2f}) "
                f"before green reclaim close."
            )
            _log_order(
                portfolio=portfolio,
                timestamp_ist=ts_iso,
                symbol=item["symbol"],
                action="ENTRY_SKIPPED_DIP_FAILED_SL",
                qty=int(item["qty_1"]),
                price=c_low,
                notes=fail_note,
                ohlc=ohlc,
                fill_reason="DIP_FAILED_SL",
                plan_date=item.get("signal_date"),
                plan_generated_at=item.get("plan_generated_at"),
            )
            return
        if c_close > c_open and c_close >= item["entry_1"] * 0.998:
            item["dip_touched"] = False
            item["dip_touched_date"] = None
            is_dip_fill = True
            qty_to_buy = int(item["qty_1"])
            fill_price = round_tick(c_close)
            new_sl = item["sl_1"]
            fill_reason = "DIP_BOUNCE_CONFIRMED"
            trigger_note = (
                f"Dip Entry 1 bounce confirmed (Green close ₹{c_close:,.2f} >= ₹{item['entry_1'] * 0.998:,.2f})."
            )
        else:
            return
    elif triggered_dip:
        risk_per_share = item["entry_1"] - item["sl_1"]
        gap_pct = round(((c_open - item["entry_1"]) / item["entry_1"]) * 100.0, 2) if item["entry_1"] > 0 else 0.0
        is_gap_down = (
            (risk_per_share > 0 and c_open < item["entry_1"] - 0.35 * risk_per_share)
            or (c_open < item["entry_1"] * 0.99)
        )
        reclaim_level = item["entry_1"] - 0.20 * risk_per_share

        if item.get("gap_down_paused_date") == c_date:
            if c_low <= item["sl_1"]:
                item["dip_failed_date"] = c_date
                return
            if (not is_gap_down) and c_close >= reclaim_level and c_close > c_open:
                item["gap_down_paused_date"] = None
                is_dip_fill = True
                qty_to_buy = int(item["qty_1"])
                fill_price = round_tick(c_close)
                new_sl = item["sl_1"]
                fill_reason = "DIP_RECLAIM"
                trigger_note = (
                    f"Dip Entry 1 filled after gap-down reclaim "
                    f"(Green close ₹{c_close:,.2f} >= ₹{reclaim_level:,.2f})."
                )
            else:
                if per_sym_gap_events is not None and item["symbol"] not in per_sym_gap_events:
                    per_sym_gap_events[item["symbol"]] = {
                        "trigger_time_ist": ts_iso,
                        "trigger_ohlc": ohlc,
                        "gap_pct": gap_pct,
                        "c_open": c_open,
                        "entry_1": item["entry_1"],
                    }
                return
        elif is_gap_down:
            item["gap_down_paused_date"] = c_date
            skip_note = (
                f"Skipped dip Entry 1 on gap-down: Open ₹{c_open:,.2f} ({gap_pct:+.2f}% vs E1 ₹{item['entry_1']:,.2f}); "
                f"waiting for green reclaim >= ₹{reclaim_level:,.2f}."
            )
            _log_order(
                portfolio=portfolio,
                timestamp_ist=ts_iso,
                symbol=item["symbol"],
                action="ENTRY_SKIPPED_GAP_DOWN",
                qty=int(item["qty_1"]),
                price=c_open,
                notes=skip_note,
                ohlc=ohlc,
                fill_reason="GAP_DOWN_GUARD",
                plan_date=item.get("signal_date"),
                plan_generated_at=item.get("plan_generated_at"),
            )
            if per_sym_gap_events is not None:
                per_sym_gap_events[item["symbol"]] = {
                    "trigger_time_ist": ts_iso,
                    "trigger_ohlc": ohlc,
                    "gap_pct": gap_pct,
                    "c_open": c_open,
                    "entry_1": item["entry_1"],
                    "note": skip_note,
                }
            return
        elif c_low <= item["sl_1"]:
            item["dip_failed_date"] = c_date
            fail_note = (
                f"Dip Entry 1 skipped: Low ₹{c_low:,.2f} pierced SL 1 (₹{item['sl_1']:,.2f}) on touch candle."
            )
            _log_order(
                portfolio=portfolio,
                timestamp_ist=ts_iso,
                symbol=item["symbol"],
                action="ENTRY_SKIPPED_DIP_FAILED_SL",
                qty=int(item["qty_1"]),
                price=c_low,
                notes=fail_note,
                ohlc=ohlc,
                fill_reason="DIP_FAILED_SL",
                plan_date=item.get("signal_date"),
                plan_generated_at=item.get("plan_generated_at"),
            )
            return
        elif c_close > c_open and c_close >= item["entry_1"]:
            is_dip_fill = True
            qty_to_buy = int(item["qty_1"])
            fill_price = round_tick(c_close)
            new_sl = item["sl_1"]
            fill_reason = "DIP_BOUNCE_CLOSE"
            trigger_note = (
                f"Dip Entry 1 single-candle green bounce (Close ₹{c_close:,.2f} >= ₹{item['entry_1']:,.2f})."
            )
        else:
            item["dip_touched"] = True
            item["dip_touched_date"] = c_date
            return
    else:
        qty_to_buy = int(item["pure_breakout_qty"])
        fill_price = round_tick(c_close)
        new_sl = item["sl_2"]
        item["qty_2"] = 0
        fill_reason = "BREAKOUT_CLOSE"
        trigger_note = f"Breakout Entry triggered (10:00+ top-35% green Close ₹{c_close:,.2f} >= ₹{item['entry_2']:,.2f})."

    # Market regime gate (Nifty 50 ^NSEI)
    regime_name = str((market_regime or {}).get("regime", "BULLISH")).upper()
    if regime_name == "BEARISH":
        _record_session_rejection(
            portfolio=portfolio,
            item=item,
            ts=ts,
            action="REJECTED_MARKET_REGIME",
            reason_code="MARKET_REGIME",
            qty=qty_to_buy,
            price=fill_price,
            notes="Market regime BEARISH (Nifty < 50 EMA): all new entries paused.",
            ohlc=ohlc,
            fill_reason="BEARISH_REGIME",
        )
        return
    if regime_name == "PULLBACK":
        if is_dip_fill or item.get("primary_setup") in ("RETEST", "SUPPORT_BOUNCE"):
            _record_session_rejection(
                portfolio=portfolio,
                item=item,
                ts=ts,
                action="REJECTED_MARKET_REGIME",
                reason_code="MARKET_REGIME",
                qty=qty_to_buy,
                price=fill_price,
                notes=f"Market regime PULLBACK (Nifty <= 20 EMA): {item.get('primary_setup', 'RETEST')} dip entries paused.",
                ohlc=ohlc,
                fill_reason="PULLBACK_NO_DIP",
            )
            return
        nifty_10d = (market_regime or {}).get("nifty_10d_return_pct")
        stk_10d = item.get("return_10d_pct")
        stk_ema50 = item.get("ema_50")
        rs_fail = False
        if nifty_10d is not None and stk_10d is not None and float(stk_10d) <= float(nifty_10d):
            rs_fail = True
        if stk_ema50 is not None and c_close <= float(stk_ema50):
            rs_fail = True
        if item.get("rs_outperforms_nifty") is False:
            rs_fail = True
        if rs_fail:
            _record_session_rejection(
                portfolio=portfolio,
                item=item,
                ts=ts,
                action="REJECTED_MARKET_REGIME",
                reason_code="MARKET_REGIME",
                qty=qty_to_buy,
                price=fill_price,
                notes=(
                    f"Market regime PULLBACK: BREAKOUT skipped (RS {stk_10d}% vs Nifty {nifty_10d}%, "
                    f"Close ₹{c_close:,.2f} vs 50 EMA {stk_ema50})."
                ),
                ohlc=ohlc,
                fill_reason="PULLBACK_WEAK_RS",
            )
            return

    funds_snap = _compute_available_funds(portfolio, funds_cfg, market_regime=market_regime)
    req_cap = round(qty_to_buy * fill_price, 2)
    eff_open_slots = funds_snap["open_positions_count"] + blocked_slots_at_ts
    eff_max_slots = funds_snap["effective_max_parallel_trades"]
    sector = item.get("sector") or get_symbol_sector(item["symbol"])
    sec_exit_pen = (blocked_sector_at_ts or {}).get(sector, 0)
    eff_sector_count = funds_snap["sector_counts"].get(sector, 0) + sec_exit_pen
    eff_avail = funds_snap["available_funds_inr"]
    if funds_cap_at_ts is not None:
        eff_avail = min(eff_avail, funds_cap_at_ts)

    if eff_open_slots >= eff_max_slots:
        _record_session_rejection(
            portfolio=portfolio,
            item=item,
            ts=ts,
            action="REJECTED_MAX_PARALLEL_TRADES",
            reason_code="MAX_PARALLEL_TRADES",
            qty=qty_to_buy,
            price=fill_price,
            notes=(
                f"Max parallel trades reached ({eff_open_slots}/{eff_max_slots}, regime={regime_name}). "
                f"Required ₹{req_cap:,.2f}."
            ),
            ohlc=ohlc,
            fill_reason="MAX_SLOTS",
        )
        return

    if eff_sector_count >= funds_snap["max_per_sector"]:
        _record_session_rejection(
            portfolio=portfolio,
            item=item,
            ts=ts,
            action="REJECTED_SECTOR_CAP",
            reason_code="SECTOR_CAP",
            qty=qty_to_buy,
            price=fill_price,
            notes=(
                f"Sector Cap: {sector} {eff_sector_count}/{funds_snap['max_per_sector']}. "
                f"Required ₹{req_cap:,.2f}."
            ),
            ohlc=ohlc,
            fill_reason="SECTOR_CAP",
        )
        return

    if eff_avail < req_cap:
        _record_session_rejection(
            portfolio=portfolio,
            item=item,
            ts=ts,
            action="REJECTED_INSUFFICIENT_FUNDS",
            reason_code="INSUFFICIENT_FUNDS",
            qty=qty_to_buy,
            price=fill_price,
            notes=f"Insufficient margin: required ₹{req_cap:,.2f}, available ₹{eff_avail:,.2f}.",
            ohlc=ohlc,
            fill_reason="INSUFFICIENT_FUNDS",
        )
        return

    # Execute BUY_T1
    item["status"] = "OPEN_T1"
    item["sector"] = sector
    item["filled_qty_1"] = qty_to_buy
    item["entry_1_fill_price"] = fill_price
    item["avg_entry_price"] = fill_price
    item["total_open_qty"] = qty_to_buy
    item["blocked_capital_inr"] = req_cap
    item["active_sl"] = new_sl
    item["entry_date"] = c_date
    item["entry_timestamp_ist"] = ts_iso
    item["trading_dates_seen"] = []
    item["sessions_held"] = 0

    _log_order(
        portfolio=portfolio,
        timestamp_ist=ts_iso,
        symbol=item["symbol"],
        action="BUY_T1",
        qty=qty_to_buy,
        price=fill_price,
        notes=trigger_note,
        ohlc=ohlc,
        fill_reason=fill_reason,
        plan_date=item.get("signal_date"),
        plan_generated_at=item.get("plan_generated_at"),
    )


def _step_open_position_candle(
    portfolio: dict[str, Any],
    item: dict[str, Any],
    ts: pd.Timestamp,
    row: pd.Series,
    funds_cfg: dict[str, Any],
    broker: str,
    is_last_candle: bool,
) -> bool:
    """Process one 5m candle for OPEN_T1 / OPEN_T1_T2. Returns True if position closed on this candle."""
    if item["status"] not in ("OPEN_T1", "OPEN_T1_T2"):
        return False

    ohlc = _row_ohlc(row)
    c_open = ohlc["open"]
    c_high = ohlc["high"]
    c_low = ohlc["low"]
    c_close = ohlc["close"]
    c_date = ts.strftime("%Y-%m-%d")
    ts_iso = ts.isoformat(timespec="seconds")

    item["ltp"] = c_close
    item["last_checked_ist"] = ts_iso
    item["last_evaluated_ts"] = ts_iso

    if item.get("entry_date"):
        seen_dates: list[str] = item.setdefault("trading_dates_seen", [])
        if c_date > item["entry_date"] and c_date not in seen_dates:
            seen_dates.append(c_date)
            item["sessions_held"] = len(seen_dates)

    if item["status"] == "OPEN_T1":
        if ts.time() < dt_time(9, 30):
            sl_px = float(item["active_sl"])
            if c_open <= sl_px * 0.98 or c_low <= sl_px * 0.975:
                exit_px = round_tick(min(sl_px, c_open))
                _close_position(
                    portfolio=portfolio,
                    item=item,
                    exit_action="SELL_SL1",
                    exit_price=exit_px,
                    exit_ts=ts,
                    broker=broker,
                    notes=(
                        f"Emergency Catastrophe SL1 hit pre-09:30 "
                        f"(Open ₹{c_open:,.2f}, Low ₹{c_low:,.2f} vs SL ₹{sl_px:,.2f})."
                    ),
                    ohlc=ohlc,
                    fill_reason="SL_CATASTROPHE_GAP",
                )
                return True
            return False

        if c_low <= item["active_sl"]:
            is_gap = c_open < item["active_sl"]
            exit_px = round_tick(min(item["active_sl"], c_open)) if is_gap else item["active_sl"]
            _close_position(
                portfolio=portfolio,
                item=item,
                exit_action="SELL_SL1",
                exit_price=exit_px,
                exit_ts=ts,
                broker=broker,
                notes=f"SL 1 hit (Low ₹{c_low:,.2f} <= ₹{item['active_sl']:,.2f}).",
                ohlc=ohlc,
                fill_reason="SL_GAP_OPEN" if is_gap else "SL_WICK",
            )
            return True

        if item["qty_2"] == 0 and c_high >= item["target_2"]:
            _close_position(
                portfolio=portfolio,
                item=item,
                exit_action="SELL_TARGET2",
                exit_price=item["target_2"],
                exit_ts=ts,
                broker=broker,
                notes=f"Target 2 hit (High ₹{c_high:,.2f} >= ₹{item['target_2']:,.2f}).",
                ohlc=ohlc,
                fill_reason="TARGET2_HIT",
            )
            return True

        if item["qty_2"] > 0 and _is_hourly_close_candle(ts, is_last_candle) and c_close >= item["entry_2"]:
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
                        timestamp_ist=ts_iso,
                        symbol=item["symbol"],
                        action="BUY_T2",
                        qty=t2_qty,
                        price=t2_price,
                        notes=f"Breakout Entry 2 filled on hourly close ₹{c_close:,.2f} >= ₹{item['entry_2']:,.2f}.",
                        ohlc=ohlc,
                        fill_reason="BREAKOUT_CLOSE",
                        plan_date=item.get("signal_date"),
                        plan_generated_at=item.get("plan_generated_at"),
                    )
                    _log_order(
                        portfolio=portfolio,
                        timestamp_ist=ts_iso,
                        symbol=item["symbol"],
                        action="MODIFY_SL_TO_SL2",
                        qty=item["total_open_qty"],
                        price=item["sl_2"],
                        notes=f"Trailed stop from SL 1 (₹{item['sl_1']:,.2f}) to SL 2 (₹{item['sl_2']:,.2f}).",
                    )
                    return False
                else:
                    item["t2_rejected_date"] = c_date
                    _log_order(
                        portfolio=portfolio,
                        timestamp_ist=ts_iso,
                        symbol=item["symbol"],
                        action="REJECTED_T2_INSUFFICIENT_FUNDS",
                        qty=t2_qty,
                        price=t2_price,
                        notes=(
                            f"Entry 2 rejected: required ₹{req_t2:,.2f}, available "
                            f"₹{funds_snap['available_funds_inr']:,.2f}. Keeping T1 with SL 1."
                        ),
                        ohlc=ohlc,
                        fill_reason="INSUFFICIENT_FUNDS",
                    )

        sessions_held = int(item.get("sessions_held", 0))
        if ts.time() >= dt_time(15, 15):
            avg_px = float(item.get("avg_entry_price") or item.get("entry_1_fill_price") or 0.0)
            should_timestop = (
                sessions_held >= 12
                or (sessions_held >= 10 and avg_px > 0 and c_close < avg_px * 0.995)
            )
            if should_timestop:
                reason_tag = (
                    "12-session hard cap"
                    if sessions_held >= 12
                    else f"{sessions_held}-session EOD underwater time-stop"
                )
                _close_position(
                    portfolio=portfolio,
                    item=item,
                    exit_action="SELL_TIMESTOP",
                    exit_price=round_tick(c_close),
                    exit_ts=ts,
                    broker=broker,
                    notes=(
                        f"Time-stop ({reason_tag} without Entry 2; "
                        f"Close ₹{c_close:,.2f} vs Avg ₹{avg_px:,.2f})."
                    ),
                    ohlc=ohlc,
                    fill_reason="TIMESTOP_CLOSE",
                )
                return True

    elif item["status"] == "OPEN_T1_T2":
        if ts.time() < dt_time(9, 30):
            sl2_px = float(item["sl_2"])
            if c_open <= sl2_px * 0.98 or c_low <= sl2_px * 0.975:
                exit_px = round_tick(min(sl2_px, c_open))
                _close_position(
                    portfolio=portfolio,
                    item=item,
                    exit_action="SELL_SL2",
                    exit_price=exit_px,
                    exit_ts=ts,
                    broker=broker,
                    notes=(
                        f"Emergency Catastrophe SL2 hit pre-09:30 "
                        f"(Open ₹{c_open:,.2f}, Low ₹{c_low:,.2f} vs SL ₹{sl2_px:,.2f})."
                    ),
                    ohlc=ohlc,
                    fill_reason="SL_CATASTROPHE_GAP",
                )
                return True
            return False

        if c_low <= item["sl_2"]:
            is_gap = c_open < item["sl_2"]
            exit_px = round_tick(min(item["sl_2"], c_open)) if is_gap else item["sl_2"]
            _close_position(
                portfolio=portfolio,
                item=item,
                exit_action="SELL_SL2",
                exit_price=exit_px,
                exit_ts=ts,
                broker=broker,
                notes=f"Trailing SL 2 hit (Low ₹{c_low:,.2f} <= ₹{item['sl_2']:,.2f}).",
                ohlc=ohlc,
                fill_reason="SL_GAP_OPEN" if is_gap else "SL_WICK",
            )
            return True
        if c_high >= item["target_2"]:
            _close_position(
                portfolio=portfolio,
                item=item,
                exit_action="SELL_TARGET2",
                exit_price=item["target_2"],
                exit_ts=ts,
                broker=broker,
                notes=f"Target 2 achieved (High ₹{c_high:,.2f} >= ₹{item['target_2']:,.2f}).",
                ohlc=ohlc,
                fill_reason="TARGET2_HIT",
            )
            return True

    return False


def _replay_symbol_candles(
    portfolio: dict[str, Any],
    item: dict[str, Any],
    df_5m: pd.DataFrame,
    funds_cfg: dict[str, Any],
    broker: str,
    now_ist: datetime,
) -> None:
    """Single-symbol replay helper preserved for compatibility."""
    if df_5m.empty:
        return
    cutoff_complete = pd.Timestamp(now_ist - timedelta(minutes=5))
    df_completed = df_5m[df_5m.index <= cutoff_complete]
    if df_completed.empty:
        return
    latest_close = round(float(df_completed["Close"].iloc[-1]), 2)
    item["ltp"] = latest_close
    last_checked_ts = pd.Timestamp(item["last_checked_ist"])
    last_checked_ts = last_checked_ts.tz_localize(IST) if last_checked_ts.tzinfo is None else last_checked_ts.tz_convert(IST)
    new_candles = df_completed[df_completed.index > last_checked_ts]
    n_new = len(new_candles)
    for idx, (ts, row) in enumerate(new_candles.iterrows()):
        if item["status"] == "WAITING_FOR_ENTRY":
            _step_waiting_entry_candle(portfolio, item, ts, row, funds_cfg)
        elif item["status"] in ("OPEN_T1", "OPEN_T1_T2"):
            _step_open_position_candle(portfolio, item, ts, row, funds_cfg, broker, is_last_candle=(idx == n_new - 1))
    if item["status"] in ("OPEN_T1", "OPEN_T1_T2") and item["total_open_qty"] > 0:
        item["unrealized_pnl_inr"] = round((item["ltp"] - item["avg_entry_price"]) * item["total_open_qty"], 2)
        item["unrealized_pnl_pct"] = round(((item["ltp"] - item["avg_entry_price"]) / item["avg_entry_price"]) * 100.0, 2)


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
    """Create an enriched per-stock audit record for execution_logs.json."""
    new_state = item["status"]
    ltp = item.get("ltp")
    is_bo_only = item.get("qty_1", 0) == 0 and item.get("pure_breakout_qty", 0) > 0
    setup_type = item.get("setup_type") or item.get("primary_setup") or "RETEST"
    sector = item.get("sector") or get_symbol_sector(item["symbol"])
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
        "sector": sector,
        "setup_type": setup_type,
        "plan_date": item.get("signal_date"),
        "plan_generated_at": item.get("plan_generated_at"),
        "entry_1": item.get("entry_1"),
        "entry_2": item.get("entry_2"),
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
            base["trigger_time_ist"] = eo.get("timestamp_ist")
            base["trigger_ohlc"] = eo.get("trigger_ohlc")
            base["fill_reason"] = eo.get("fill_reason")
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
        base["trigger_time_ist"] = bo["timestamp_ist"]
        base["trigger_ohlc"] = bo.get("trigger_ohlc")
        base["fill_reason"] = bo.get("fill_reason")
        base["fill_price"] = bo["price"]
        base["qty"] = bo["qty"]
        base["blocked_capital_inr"] = item.get("blocked_capital_inr")
        fill_hhmm = bo["timestamp_ist"][11:16] if len(bo["timestamp_ist"]) >= 16 else bo["timestamp_ist"]
        base["detail_note"] = (
            f"ENTRY_HIT ({bo.get('fill_reason', 'FILL')}): Bought {bo['qty']} @ ₹{bo['price']:,.2f} at {fill_hhmm} IST "
            f"(Blocked ₹{item.get('blocked_capital_inr', 0):,.2f})."
        )
        return base

    # Priority 3: Rejected Entry 1 (Funds / Max Slots / Sector Cap)
    if "REJECTED_INSUFFICIENT_FUNDS" in actions_map:
        ro = actions_map["REJECTED_INSUFFICIENT_FUNDS"]
        base["outcome"] = "ENTRY_MISSED"
        base["miss_reason"] = "MISSED_INSUFFICIENT_FUNDS"
        base["fill_reason"] = ro.get("fill_reason", "INSUFFICIENT_FUNDS")
        base["missed_price"] = ro["price"]
        base["missed_timestamp_ist"] = ro["timestamp_ist"]
        base["trigger_time_ist"] = ro["timestamp_ist"]
        base["trigger_ohlc"] = ro.get("trigger_ohlc")
        base["detail_note"] = f"MISSED (Funds): {ro['notes']}"
        return base

    if "REJECTED_MAX_PARALLEL_TRADES" in actions_map:
        ro = actions_map["REJECTED_MAX_PARALLEL_TRADES"]
        base["outcome"] = "ENTRY_MISSED"
        base["miss_reason"] = "MISSED_MAX_SLOTS"
        base["fill_reason"] = ro.get("fill_reason", "MAX_SLOTS")
        base["missed_price"] = ro["price"]
        base["missed_timestamp_ist"] = ro["timestamp_ist"]
        base["trigger_time_ist"] = ro["timestamp_ist"]
        base["trigger_ohlc"] = ro.get("trigger_ohlc")
        base["detail_note"] = f"MISSED (Max Slots): {ro['notes']}"
        return base

    if "REJECTED_SECTOR_CAP" in actions_map:
        ro = actions_map["REJECTED_SECTOR_CAP"]
        base["outcome"] = "ENTRY_MISSED"
        base["miss_reason"] = "MISSED_SECTOR_CAP"
        base["fill_reason"] = ro.get("fill_reason", "SECTOR_CAP")
        base["missed_price"] = ro["price"]
        base["missed_timestamp_ist"] = ro["timestamp_ist"]
        base["trigger_time_ist"] = ro["timestamp_ist"]
        base["trigger_ohlc"] = ro.get("trigger_ohlc")
        base["detail_note"] = f"MISSED ({ro['notes']})"
        return base

    if "REJECTED_MARKET_REGIME" in actions_map:
        ro = actions_map["REJECTED_MARKET_REGIME"]
        base["outcome"] = "ENTRY_MISSED"
        base["miss_reason"] = "MISSED_MARKET_REGIME"
        base["fill_reason"] = ro.get("fill_reason", "MARKET_REGIME")
        base["missed_price"] = ro["price"]
        base["missed_timestamp_ist"] = ro["timestamp_ist"]
        base["trigger_time_ist"] = ro["timestamp_ist"]
        base["trigger_ohlc"] = ro.get("trigger_ohlc")
        base["detail_note"] = f"MISSED ({ro['notes']})"
        return base

    if "ENTRY_SKIPPED_DIP_FAILED_SL" in actions_map:
        fo = actions_map["ENTRY_SKIPPED_DIP_FAILED_SL"]
        base["outcome"] = "ENTRY_MISSED"
        base["miss_reason"] = "DIP_FAILED_SL"
        base["fill_reason"] = "DIP_FAILED_SL"
        base["missed_price"] = fo["price"]
        base["missed_timestamp_ist"] = fo["timestamp_ist"]
        base["trigger_time_ist"] = fo["timestamp_ist"]
        base["trigger_ohlc"] = fo.get("trigger_ohlc")
        base["detail_note"] = fo["notes"]
        return base

    if "ENTRY_SKIPPED_GAP_DOWN" in actions_map:
        go = actions_map["ENTRY_SKIPPED_GAP_DOWN"]
        base["outcome"] = "ENTRY_SKIPPED_GAP_DOWN"
        base["miss_reason"] = "GAP_DOWN_GUARD"
        base["fill_reason"] = "GAP_DOWN_GUARD"
        base["missed_price"] = go["price"]
        base["missed_timestamp_ist"] = go["timestamp_ist"]
        base["trigger_time_ist"] = go["timestamp_ist"]
        base["trigger_ohlc"] = go.get("trigger_ohlc")
        base["detail_note"] = go["notes"]
        return base

    # Priority 4: T2 Hit / T2 Missed
    if "BUY_T2" in actions_map:
        t2o = actions_map["BUY_T2"]
        base["outcome"] = "T2_HIT"
        base["fill_timestamp_ist"] = t2o["timestamp_ist"]
        base["trigger_time_ist"] = t2o["timestamp_ist"]
        base["trigger_ohlc"] = t2o.get("trigger_ohlc")
        base["fill_reason"] = t2o.get("fill_reason", "BREAKOUT_CLOSE")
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
        base["fill_reason"] = ro.get("fill_reason", "INSUFFICIENT_FUNDS")
        base["missed_price"] = ro["price"]
        base["missed_timestamp_ist"] = ro["timestamp_ist"]
        base["trigger_time_ist"] = ro["timestamp_ist"]
        base["trigger_ohlc"] = ro.get("trigger_ohlc")
        base["detail_note"] = f"T2_MISSED: {ro['notes']}"
        return base

    # Priority 5: Still WAITING_FOR_ENTRY -> Missed (Pre-9:30 / Gap-Through) or Not Hit
    if new_state == "WAITING_FOR_ENTRY":
        if window_info.get("pre930_hit") is not None:
            m_ts, m_px = window_info["pre930_hit"]
            base["outcome"] = "ENTRY_MISSED"
            base["miss_reason"] = "MISSED_PRE_930_FILTER"
            base["fill_reason"] = "PRE_0930_FILTER"
            base["missed_price"] = m_px
            base["missed_timestamp_ist"] = m_ts.isoformat(timespec="seconds")
            base["trigger_time_ist"] = m_ts.isoformat(timespec="seconds")
            base["detail_note"] = (
                f"MISSED: Low ₹{m_px:,.2f} hit at {m_ts.strftime('%H:%M')} IST "
                f"(blocked by 09:30 AM entry filter)."
            )
            return base

        if window_info.get("gap_through_hit") is not None:
            g_ts, g_px = window_info["gap_through_hit"]
            base["outcome"] = "ENTRY_MISSED"
            base["miss_reason"] = "MISSED_GAP_THROUGH"
            base["fill_reason"] = "GAP_THROUGH"
            base["missed_price"] = g_px
            base["missed_timestamp_ist"] = g_ts.isoformat(timespec="seconds")
            base["trigger_time_ist"] = g_ts.isoformat(timespec="seconds")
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


def _replay_portfolio_chronologically(
    portfolio: dict[str, Any],
    funds_cfg: dict[str, Any],
    broker: str,
    active_provider: MarketDataProvider,
    now_ist: datetime,
    run_logger: TradeRunLogger,
    market_regime: dict[str, Any] | None = None,
) -> None:
    """Fetch 5m candles for active/waiting symbols and replay in unified chronological order."""
    cutoff_complete = pd.Timestamp(now_ist - timedelta(minutes=5))
    eval_contexts: list[dict[str, Any]] = []
    candles_by_symbol: dict[str, pd.DataFrame] = {}

    for item in portfolio["monitoring_bucket"]:
        if item["status"] not in ("WAITING_FOR_ENTRY", "OPEN_T1", "OPEN_T1_T2"):
            continue
        prev_state = item["status"]
        sym = item["symbol"]
        try:
            df_5m = active_provider.get_intraday_5m(item["ticker"], lookback_days=5)
            window_info = _inspect_candle_window(item, df_5m, now_ist)

            new_candles = pd.DataFrame()
            if not df_5m.empty:
                df_completed = df_5m[df_5m.index <= cutoff_complete]
                if not df_completed.empty:
                    item["ltp"] = round(float(df_completed["Close"].iloc[-1]), 2)
                    last_checked_ts = pd.Timestamp(item["last_checked_ist"])
                    last_checked_ts = (
                        last_checked_ts.tz_localize(IST)
                        if last_checked_ts.tzinfo is None
                        else last_checked_ts.tz_convert(IST)
                    )
                    new_candles = df_completed[df_completed.index > last_checked_ts]

            candles_by_symbol[sym] = new_candles
            eval_contexts.append(
                {
                    "item": item,
                    "prev_state": prev_state,
                    "window_info": window_info,
                    "last_ts": new_candles.index[-1] if not new_candles.empty else None,
                    "emitted": [],
                }
            )
        except Exception as exc:
            print(f"[WARN] Market data/evaluation error for {sym}: {exc}", file=sys.stderr)
            run_logger.add_evaluation(
                {
                    "symbol": sym,
                    "sector": item.get("sector") or get_symbol_sector(sym),
                    "setup_type": item.get("setup_type") or item.get("primary_setup"),
                    "plan_date": item.get("signal_date"),
                    "plan_generated_at": item.get("plan_generated_at"),
                    "entry_1": item.get("entry_1"),
                    "entry_2": item.get("entry_2"),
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

    all_timestamps = sorted({ts for df in candles_by_symbol.values() for ts in df.index})
    ctx_by_sym = {ctx["item"]["symbol"]: ctx for ctx in eval_contexts}
    gap_events_by_sym: dict[str, dict[str, Any]] = {}

    for ts in all_timestamps:
        # Capture available margin BEFORE evaluating OPEN exits at `ts` so freed slots/cash only open on > ts
        pre_exit_funds = _compute_available_funds(portfolio, funds_cfg, market_regime=market_regime)
        avail_cap_for_ts = pre_exit_funds["available_funds_inr"]
        exited_at_ts = 0
        sector_exited_at_ts: dict[str, int] = {}

        # Step A: Process OPEN positions at `ts`
        for ctx in eval_contexts:
            item = ctx["item"]
            sym = item["symbol"]
            df_c = candles_by_symbol.get(sym)
            if df_c is None or ts not in df_c.index:
                continue
            if item["status"] in ("OPEN_T1", "OPEN_T1_T2"):
                row = df_c.loc[ts]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[-1]
                ord_start = len(portfolio["order_history"])
                is_last = bool(ctx["last_ts"] is not None and ts == ctx["last_ts"])
                closed = _step_open_position_candle(portfolio, item, ts, row, funds_cfg, broker, is_last_candle=is_last)
                ctx["emitted"].extend(o for o in portfolio["order_history"][ord_start:] if o["symbol"] == sym)
                if closed:
                    exited_at_ts += 1
                    sec = item.get("sector") or get_symbol_sector(sym)
                    sector_exited_at_ts[sec] = sector_exited_at_ts.get(sec, 0) + 1

        # Step B: Process WAITING_FOR_ENTRY items at `ts` (strictly respecting slots freed at earlier timestamps < ts)
        for ctx in eval_contexts:
            item = ctx["item"]
            sym = item["symbol"]
            df_c = candles_by_symbol.get(sym)
            if df_c is None or ts not in df_c.index:
                continue
            if item["status"] == "WAITING_FOR_ENTRY":
                row = df_c.loc[ts]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[-1]
                ord_start = len(portfolio["order_history"])
                before_blocked = float(item.get("blocked_capital_inr", 0.0))
                _step_waiting_entry_candle(
                    portfolio=portfolio,
                    item=item,
                    ts=ts,
                    row=row,
                    funds_cfg=funds_cfg,
                    blocked_slots_at_ts=exited_at_ts,
                    blocked_sector_at_ts=sector_exited_at_ts,
                    funds_cap_at_ts=avail_cap_for_ts,
                    per_sym_gap_events=gap_events_by_sym,
                    market_regime=market_regime,
                )
                newly_blocked = max(0.0, float(item.get("blocked_capital_inr", 0.0)) - before_blocked)
                avail_cap_for_ts = max(0.0, avail_cap_for_ts - newly_blocked)
                ctx["emitted"].extend(o for o in portfolio["order_history"][ord_start:] if o["symbol"] == sym)

    # Refresh final unrealized P&L and emit structured evaluations
    for ctx in eval_contexts:
        item = ctx["item"]
        sym = item["symbol"]
        if item["status"] in ("OPEN_T1", "OPEN_T1_T2") and item["total_open_qty"] > 0:
            item["unrealized_pnl_inr"] = round((item["ltp"] - item["avg_entry_price"]) * item["total_open_qty"], 2)
            item["unrealized_pnl_pct"] = round(
                ((item["ltp"] - item["avg_entry_price"]) / item["avg_entry_price"]) * 100.0, 2
            )
        ev = _build_stock_evaluation(item, ctx["prev_state"], ctx["window_info"], ctx["emitted"])
        if ev.get("outcome") == "ENTRY_NOT_HIT" and sym in gap_events_by_sym:
            ge = gap_events_by_sym[sym]
            ev["outcome"] = "ENTRY_SKIPPED_GAP_DOWN"
            ev["miss_reason"] = "GAP_DOWN_GUARD"
            ev["fill_reason"] = "GAP_DOWN_GUARD"
            ev["trigger_time_ist"] = ge["trigger_time_ist"]
            ev["trigger_ohlc"] = ge["trigger_ohlc"]
            ev["detail_note"] = ge.get("note") or (
                f"Skipped dip Entry 1 on gap-down ({ge['gap_pct']:+.2f}%): "
                f"Open ₹{ge['c_open']:,.2f} vs E1 ₹{ge['entry_1']:,.2f}."
            )
        run_logger.add_evaluation(ev)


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
                "max_parallel_trades": 3,
                "max_per_sector": 1,
                "data_provider": "yfinance",
                "reinvest_realized_pnl": False,
            },
        )
        broker = normalize_broker(cfg.get("broker", "Zerodha"))
        data_provider_name = str(funds_cfg.get("data_provider", "yfinance")).strip().lower()
        active_provider = provider or get_market_data_provider(data_provider_name)
        market_regime = _resolve_market_regime(swing_plan, active_provider, now)

        existing = load_json_safe(portfolio_path)
        portfolio = copy.deepcopy(existing) if existing else _init_empty_portfolio()
        today_str = now.strftime("%Y-%m-%d")

        # Step 1: Reconcile WAITING_FOR_ENTRY & queue READY NOW setups
        _sync_ready_now_bucket(portfolio, swing_plan, now, run_logger=run_logger)

        # Step 2: Replay 5m candles in unified chronological order
        _replay_portfolio_chronologically(
            portfolio=portfolio,
            funds_cfg=funds_cfg,
            broker=broker,
            active_provider=active_provider,
            now_ist=now,
            run_logger=run_logger,
            market_regime=market_regime,
        )

        # Keep same-day REJECTED entries so they are not re-queued mid-day; prune closed/pruned/expired
        portfolio["monitoring_bucket"] = [
            item
            for item in portfolio["monitoring_bucket"]
            if item["status"] in ("WAITING_FOR_ENTRY", "OPEN_T1", "OPEN_T1_T2")
            or (item["status"] == "REJECTED" and item.get("rejected_date") == today_str)
        ]

        funds_summary = _compute_available_funds(portfolio, funds_cfg, market_regime=market_regime)
        run_logger.set_funds_snapshot(funds_summary)
        profits_summary = _compute_profits_summary(portfolio, funds_cfg)
        strategy_stats = _compute_strategy_stats(portfolio, funds_summary)

        portfolio["meta"]["last_refreshed_ist"] = now.strftime("%d %b %Y, %I:%M %p IST")
        portfolio["meta"]["last_refreshed_iso"] = now.isoformat(timespec="seconds")
        portfolio["meta"]["market_regime"] = market_regime
        portfolio["funds_summary"] = funds_summary
        portfolio["profits_summary"] = profits_summary
        portfolio["scanner_rules"] = {
            "capital_inr": float(cfg.get("capital_inr", 13300)),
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
