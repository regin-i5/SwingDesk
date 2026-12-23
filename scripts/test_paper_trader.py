#!/usr/bin/env python3
"""Unit tests for Paper Trading Engine: fund/slot rejections, entries, exits, tie-breaker, dry-run."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest import mock
from zoneinfo import ZoneInfo

import pandas as pd

from market_data_provider import MarketDataProvider
import paper_trader as pt

IST = ZoneInfo("Asia/Kolkata")


class MockMarketDataProvider(MarketDataProvider):
    """Deterministic in-memory 5m candle feed for testing."""

    def __init__(self, candles_by_symbol: dict[str, pd.DataFrame]) -> None:
        self.candles_by_symbol = candles_by_symbol

    def get_intraday_5m(self, symbol: str, lookback_days: int = 5) -> pd.DataFrame:
        return self.candles_by_symbol[symbol]


def _make_5m_df(rows: list[tuple[str, float, float, float, float]]) -> pd.DataFrame:
    idx = pd.DatetimeIndex([pd.Timestamp(ts, tz=IST) for ts, *_ in rows])
    data = {
        "Open": [r[1] for r in rows],
        "High": [r[2] for r in rows],
        "Low": [r[3] for r in rows],
        "Close": [r[4] for r in rows],
        "Volume": [10000 for _ in rows],
    }
    return pd.DataFrame(data, index=idx)


def _sample_stock(symbol: str, e1: float, e2: float, sl1: float, sl2: float, t2: float, q1: int, q2: int, setup: str = "RETEST") -> dict:
    return {
        "ticker": f"{symbol}.NS",
        "symbol": symbol,
        "name": f"{symbol} Ltd",
        "primary_setup": setup,
        "indicators": {"last_close": e1 + 2.0},
        "levels": {
            "entry_1": e1,
            "entry_2": e2,
            "sl_1": sl1,
            "sl_2": sl2,
            "target_1": (e2 + t2) / 2.0,
            "target_2": t2,
        },
        "sizing": {
            "two_tranche": {"qty_1": q1, "qty_2": q2},
            "pure_breakout": {"qty": q1},
        },
        "ai_analysis": {"verdict": "READY NOW"},
    }


class TestPaperTrader(unittest.TestCase):
    def _setup_workspace(self, tmp: str, stocks: list[dict], initial_funds: float = 40000, max_parallel: int = 4, broker: str = "Zerodha"):
        root = Path(tmp)
        swing_p = root / "swing_plan.json"
        cfg_p = root / "config.json"
        funds_p = root / "paper_funds.json"
        docs_funds_p = root / "docs_paper_funds.json"
        port_p = root / "paper_portfolio.json"

        swing_p.write_text(
            json.dumps({"meta": {"signal_date": "2026-12-11"}, "stocks": stocks}),
            encoding="utf-8",
        )
        cfg_p.write_text(
            json.dumps({"capital_inr": 10000, "max_net_risk_inr": 500, "broker": broker}),
            encoding="utf-8",
        )
        funds_p.write_text(
            json.dumps(
                {
                    "initial_funds_inr": initial_funds,
                    "max_parallel_trades": max_parallel,
                    "data_provider": "yfinance",
                    "reinvest_realized_pnl": True,
                }
            ),
            encoding="utf-8",
        )
        return swing_p, cfg_p, funds_p, docs_funds_p, port_p

    def _log_kwargs(self, tmp: str) -> dict[str, Path]:
        root = Path(tmp)
        return {
            "execution_logs_path": root / "execution_logs.json",
            "logs_dir": root / "logs",
        }

    def test_entry1_entry2_target2_and_delivery_charges(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stocks = [_sample_stock("TESTA", e1=100.0, e2=106.0, sl1=95.0, sl2=101.0, t2=120.0, q1=40, q2=40)]
            paths = self._setup_workspace(tmp, stocks, initial_funds=40000, max_parallel=4, broker="Zerodha")
            df = _make_5m_df([
                # Pre-09:30 should be ignored for Entry 1
                ("2026-12-14 09:20:00", 101.0, 102.0, 99.0, 101.0),
                # 09:35 hits Entry 1 (Low <= 100)
                ("2026-12-14 09:35:00", 101.0, 102.0, 99.5, 101.5),
                # 10:15 hourly close >= 106 triggers Entry 2 & SL trail
                ("2026-12-14 10:15:00", 105.0, 107.0, 104.5, 106.5),
                # Next day 11:20 hits Target 2 (High >= 120) -> Delivery charges apply
                ("2026-12-15 11:20:00", 118.0, 121.0, 117.5, 119.5),
            ])
            provider = MockMarketDataProvider({"TESTA.NS": df})
            now = datetime(2026, 12, 15, 11, 35, tzinfo=IST)
            port = pt.run_paper_trader(*paths, provider=provider, now_ist=now, **self._log_kwargs(tmp))

            actions = [o["action"] for o in port["order_history"]]
            self.assertEqual(
                actions,
                ["QUEUED_READY_NOW", "BUY_T1", "BUY_T2", "MODIFY_SL_TO_SL2", "SELL_TARGET2"],
            )
            self.assertEqual(len(port["closed_trades"]), 1)
            trade = port["closed_trades"][0]
            self.assertEqual(trade["trade_type"], "DELIVERY")
            self.assertEqual(trade["hold_days"], 1)
            self.assertEqual(trade["qty"], 80)
            self.assertGreater(trade["charges_inr"], 15.34)
            self.assertGreater(trade["net_pnl_inr"], 0.0)
            self.assertEqual(port["funds_summary"]["blocked_margin_inr"], 0.0)
            self.assertGreater(port["funds_summary"]["available_funds_inr"], 40000.0)

    def test_conservative_sl_first_tie_breaker_on_same_candle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stocks = [_sample_stock("TIEB", e1=100.0, e2=106.0, sl1=95.0, sl2=101.0, t2=120.0, q1=40, q2=40)]
            paths = self._setup_workspace(tmp, stocks)
            df = _make_5m_df([
                ("2026-12-14 09:35:00", 101.0, 102.0, 99.5, 101.5),
                ("2026-12-14 10:15:00", 105.0, 107.0, 104.5, 106.5),
                # Same candle touches BOTH sl_2 (101) AND target_2 (120) -> SL2 MUST fill first
                ("2026-12-14 10:25:00", 106.0, 121.0, 100.5, 115.0),
            ])
            provider = MockMarketDataProvider({"TIEB.NS": df})
            now = datetime(2026, 12, 14, 10, 35, tzinfo=IST)
            port = pt.run_paper_trader(*paths, provider=provider, now_ist=now, **self._log_kwargs(tmp))

            self.assertEqual(port["closed_trades"][0]["exit_reason"], "SELL_SL2")

    def test_insufficient_funds_and_max_parallel_trades_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 2 stocks fit in 4-slot cap? Set max_parallel=1 and initial_funds=6000
            stocks = [
                _sample_stock("ONE", e1=100.0, e2=106.0, sl1=95.0, sl2=101.0, t2=120.0, q1=50, q2=50),  # T1=5000, T2=5300 (T2 rejected!)
                _sample_stock("TWO", e1=100.0, e2=106.0, sl1=95.0, sl2=101.0, t2=120.0, q1=50, q2=50),  # Rejected max parallel
                _sample_stock("THREE", e1=100.0, e2=106.0, sl1=95.0, sl2=101.0, t2=120.0, q1=80, q2=10),
            ]
            paths = self._setup_workspace(tmp, stocks, initial_funds=6000, max_parallel=1)
            df_one = _make_5m_df([
                ("2026-12-14 09:35:00", 100.5, 101.5, 99.5, 101.0),
                ("2026-12-14 10:15:00", 105.0, 107.0, 104.5, 106.5),
            ])
            df_two = _make_5m_df([
                ("2026-12-14 09:40:00", 100.5, 101.5, 99.5, 101.0),
            ])
            df_three = _make_5m_df([
                ("2026-12-14 09:45:00", 100.5, 101.5, 99.5, 101.0),
            ])
            provider = MockMarketDataProvider({"ONE.NS": df_one, "TWO.NS": df_two, "THREE.NS": df_three})
            now = datetime(2026, 12, 14, 10, 35, tzinfo=IST)
            port = pt.run_paper_trader(*paths, provider=provider, now_ist=now, **self._log_kwargs(tmp))

            actions = [o["action"] for o in port["order_history"]]
            self.assertIn("BUY_T1", actions)
            self.assertIn("REJECTED_T2_INSUFFICIENT_FUNDS", actions)
            self.assertIn("REJECTED_MAX_PARALLEL_TRADES", actions)

            # Now test insufficient funds on Entry 1 when slots are available
            with tempfile.TemporaryDirectory() as tmp2:
                paths2 = self._setup_workspace(tmp2, [_sample_stock("BIG", 100.0, 106.0, 95.0, 101.0, 120.0, 80, 10)], initial_funds=5000, max_parallel=4)
                port2 = pt.run_paper_trader(*paths2, provider=MockMarketDataProvider({"BIG.NS": df_two}), now_ist=now, **self._log_kwargs(tmp2))
                self.assertEqual(port2["order_history"][-1]["action"], "REJECTED_INSUFFICIENT_FUNDS")

    def test_10_session_eod_timestop_and_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stocks = [_sample_stock("TIME", e1=100.0, e2=110.0, sl1=95.0, sl2=101.0, t2=125.0, q1=40, q2=40)]
            paths = self._setup_workspace(tmp, stocks)
            rows = [("2026-12-14 09:35:00", 100.5, 102.0, 99.5, 101.0)]
            # Sessions 1..9 must NOT trigger time-stop even if underwater at 15:20
            for d in ("15", "16", "17", "18", "21", "22", "23", "24", "28"):
                rows.append((f"2026-12-{d} 15:20:00", 99.0, 99.5, 98.0, 98.5))
            # Session 10 morning (09:30) must NOT trigger time-stop; only 15:15+ EOD when underwater (< 0.995 * avg)
            rows.append(("2026-12-29 09:30:00", 98.5, 99.0, 98.0, 98.5))
            rows.append(("2026-12-29 15:20:00", 98.5, 99.0, 98.0, 98.5))
            df = _make_5m_df(rows)
            provider = MockMarketDataProvider({"TIME.NS": df})
            now = datetime(2026, 12, 29, 15, 35, tzinfo=IST)

            # Dry run should not create portfolio_path
            port_dry = pt.run_paper_trader(*paths, provider=provider, now_ist=now, dry_run=True)
            self.assertFalse(paths[4].exists())
            self.assertEqual(len(port_dry["closed_trades"]), 1)
            self.assertEqual(port_dry["closed_trades"][0]["exit_reason"], "SELL_TIMESTOP")
            self.assertEqual(port_dry["closed_trades"][0]["exit_timestamp_ist"], "2026-12-29T15:20:00+05:30")
            self.assertEqual(port_dry["closed_trades"][0]["sessions_held"], 10)

    def test_profit_vault_separation_vs_reinvest_toggle(self) -> None:
        # Target 2 profit ~ +₹680 net on 50 shares * (114.60 - 100.00) - charges (~₹50) = +₹680
        with tempfile.TemporaryDirectory() as tmp:
            stocks = [_sample_stock("VAULT", e1=100.0, e2=106.0, sl1=95.0, sl2=101.0, t2=114.60, q1=50, q2=0, setup="RETEST")]
            df = _make_5m_df([
                ("2026-12-14 09:35:00", 100.1, 102.0, 99.5, 100.2),
                ("2026-12-14 11:15:00", 112.0, 115.0, 111.5, 114.6),
            ])
            provider = MockMarketDataProvider({"VAULT.NS": df})
            now = datetime(2026, 12, 14, 11, 35, tzinfo=IST)

            # 1) Reinvest OFF (default): profit stays parked in Vault, available_to_trade stays 40000
            paths_off = self._setup_workspace(tmp, stocks, initial_funds=40000, max_parallel=4, broker="Zerodha")
            funds_off = json.loads(paths_off[2].read_text(encoding="utf-8"))
            funds_off["reinvest_realized_pnl"] = False
            paths_off[2].write_text(json.dumps(funds_off), encoding="utf-8")

            port_off = pt.run_paper_trader(*paths_off, provider=provider, now_ist=now, dry_run=True, **self._log_kwargs(tmp))
            net_win = port_off["profits_summary"]["net_realized_pnl_inr"]
            self.assertGreater(net_win, 650.0)
            self.assertEqual(port_off["funds_summary"]["available_to_trade_inr"], 40000.0)
            self.assertEqual(port_off["profits_summary"]["parked_profits_inr"], net_win)
            self.assertEqual(port_off["profits_summary"]["reinvested_profits_inr"], 0.0)

            # 2) Reinvest ON: profit compounds into available_to_trade, parked_profits stays 0
            funds_on = dict(funds_off, reinvest_realized_pnl=True)
            paths_off[2].write_text(json.dumps(funds_on), encoding="utf-8")

            port_on = pt.run_paper_trader(*paths_off, provider=provider, now_ist=now, dry_run=True, **self._log_kwargs(tmp))
            self.assertEqual(port_on["funds_summary"]["available_to_trade_inr"], round(40000.0 + net_win, 2))
            self.assertEqual(port_on["profits_summary"]["parked_profits_inr"], 0.0)
            self.assertEqual(port_on["profits_summary"]["reinvested_profits_inr"], net_win)

    def test_logging_entry_not_hit_and_empty_bucket(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stocks = [_sample_stock("MISS", e1=166.50, e2=175.0, sl1=160.0, sl2=168.0, t2=190.0, q1=30, q2=20)]
            paths = self._setup_workspace(tmp, stocks)
            log_kw = self._log_kwargs(tmp)
            df = _make_5m_df([
                ("2026-12-14 09:35:00", 168.0, 169.0, 167.80, 168.50),
                ("2026-12-14 10:15:00", 168.5, 169.2, 167.40, 168.10),
            ])
            provider = MockMarketDataProvider({"MISS.NS": df})
            now = datetime(2026, 12, 14, 10, 35, tzinfo=IST)
            pt.run_paper_trader(*paths, provider=provider, now_ist=now, **log_kw)

            logs_json = json.loads(log_kw["execution_logs_path"].read_text(encoding="utf-8"))
            self.assertEqual(logs_json["runs"][0]["status"], "SUCCESS")
            self.assertEqual(logs_json["runs"][0]["summary_counts"]["entries_not_hit"], 1)
            ev = logs_json["runs"][0]["stock_evaluations"][0]
            self.assertEqual(ev["outcome"], "ENTRY_NOT_HIT")
            self.assertGreater(ev["distance_to_entry_pct"], 0.0)
            self.assertIn("167.40", ev["detail_note"])
            daily_log = log_kw["logs_dir"] / "2026-12-14.log"
            self.assertTrue(daily_log.is_file())
            self.assertIn("ENTRY_NOT_HIT", daily_log.read_text(encoding="utf-8"))

        # Empty bucket should also record a clean proof-of-run entry
        with tempfile.TemporaryDirectory() as tmp_empty:
            paths_e = self._setup_workspace(tmp_empty, [])
            log_kw_e = self._log_kwargs(tmp_empty)
            now = datetime(2026, 12, 14, 9, 35, tzinfo=IST)
            pt.run_paper_trader(*paths_e, provider=MockMarketDataProvider({}), now_ist=now, **log_kw_e)
            logs_e = json.loads(log_kw_e["execution_logs_path"].read_text(encoding="utf-8"))
            self.assertEqual(logs_e["runs"][0]["status"], "SUCCESS")
            self.assertIn("0 READY NOW", logs_e["runs"][0]["note"])

    def test_logging_missed_pre_930_and_insufficient_funds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stocks = [
                _sample_stock("EARLY", e1=166.50, e2=175.0, sl1=160.0, sl2=168.0, t2=190.0, q1=30, q2=20),
                _sample_stock("POOR", e1=100.0, e2=110.0, sl1=95.0, sl2=102.0, t2=125.0, q1=90, q2=10),
            ]
            paths = self._setup_workspace(tmp, stocks, initial_funds=5000, max_parallel=4)
            log_kw = self._log_kwargs(tmp)
            df_early = _make_5m_df([
                ("2026-12-14 09:20:00", 167.0, 167.5, 166.10, 167.20),
                ("2026-12-14 09:35:00", 167.5, 168.5, 167.20, 168.00),
            ])
            df_poor = _make_5m_df([
                ("2026-12-14 09:35:00", 100.50, 102.0, 99.50, 101.00),
            ])
            provider = MockMarketDataProvider({"EARLY.NS": df_early, "POOR.NS": df_poor})
            now = datetime(2026, 12, 14, 10, 35, tzinfo=IST)
            pt.run_paper_trader(*paths, provider=provider, now_ist=now, **log_kw)

            logs_json = json.loads(log_kw["execution_logs_path"].read_text(encoding="utf-8"))
            run = logs_json["runs"][0]
            self.assertEqual(run["summary_counts"]["entries_missed"], 2)
            by_sym = {e["symbol"]: e for e in run["stock_evaluations"]}
            self.assertEqual(by_sym["EARLY"]["outcome"], "ENTRY_MISSED")
            self.assertEqual(by_sym["EARLY"]["miss_reason"], "MISSED_PRE_930_FILTER")
            self.assertIn("09:20 IST", by_sym["EARLY"]["detail_note"])
            self.assertEqual(by_sym["POOR"]["outcome"], "ENTRY_MISSED")
            self.assertEqual(by_sym["POOR"]["miss_reason"], "MISSED_INSUFFICIENT_FUNDS")

    def test_logging_partial_warn_and_fatal_crash_persistence(self) -> None:
        class FailingOneProvider(MarketDataProvider):
            def get_intraday_5m(self, symbol: str, lookback_days: int = 5) -> pd.DataFrame:
                if symbol == "BAD.NS":
                    raise RuntimeError("Simulated Yahoo timeout")
                return _make_5m_df([("2026-12-14 09:35:00", 100.5, 102.0, 99.5, 101.0)])

        with tempfile.TemporaryDirectory() as tmp:
            stocks = [
                _sample_stock("BAD", e1=100.0, e2=106.0, sl1=95.0, sl2=101.0, t2=120.0, q1=40, q2=40),
                _sample_stock("GOOD", e1=100.0, e2=106.0, sl1=95.0, sl2=101.0, t2=120.0, q1=40, q2=40),
            ]
            paths = self._setup_workspace(tmp, stocks)
            log_kw = self._log_kwargs(tmp)
            now = datetime(2026, 12, 14, 10, 35, tzinfo=IST)
            port = pt.run_paper_trader(*paths, provider=FailingOneProvider(), now_ist=now, **log_kw)

            logs_json = json.loads(log_kw["execution_logs_path"].read_text(encoding="utf-8"))
            self.assertEqual(logs_json["runs"][0]["status"], "PARTIAL_WARN")
            self.assertEqual(logs_json["runs"][0]["summary_counts"]["data_errors"], 1)
            self.assertEqual(logs_json["runs"][0]["summary_counts"]["entries_hit"], 1)
            self.assertEqual(port["funds_summary"]["open_positions_count"], 1)

            # Now simulate an unhandled top-level crash and verify logs + step summary are flushed
            paths[2].write_text("{corrupt-json", encoding="utf-8")
            step_summary_path = Path(tmp) / "step_summary.md"
            with mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(step_summary_path)}):
                with self.assertRaises(json.JSONDecodeError):
                    pt.run_paper_trader(*paths, provider=FailingOneProvider(), now_ist=now, **log_kw)

            after_crash = json.loads(log_kw["execution_logs_path"].read_text(encoding="utf-8"))
            self.assertEqual(after_crash["runs"][0]["status"], "FAILED")
            self.assertEqual(after_crash["runs"][0]["error_detail"]["type"], "JSONDecodeError")
            self.assertIn("Traceback", (log_kw["logs_dir"] / "2026-12-14.log").read_text(encoding="utf-8"))
            self.assertIn("FAILED", step_summary_path.read_text(encoding="utf-8"))

    def test_1_stale_queue_pruning_and_level_refresh(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Initial plan queues WIPRO (dropped later) and TECHM (refreshed later) plus MOTHERSON (opened)
            stocks_day1 = [
                _sample_stock("WIPRO", e1=195.9, e2=205.95, sl1=190.05, sl2=195.0, t2=226.95, q1=30, q2=20),
                _sample_stock("TECHM", e1=940.0, e2=978.0, sl1=909.0, sl2=940.0, t2=1062.0, q1=5, q2=5),
                _sample_stock("MOTHERSON", e1=168.0, e2=175.0, sl1=161.0, sl2=168.0, t2=192.0, q1=29, q2=29),
            ]
            paths = self._setup_workspace(tmp, stocks_day1)
            log_kw = self._log_kwargs(tmp)
            provider = MockMarketDataProvider(
                {
                    "WIPRO.NS": _make_5m_df([("2026-12-14 09:35:00", 198.0, 199.0, 197.0, 198.0)]),
                    "TECHM.NS": _make_5m_df([("2026-12-14 09:35:00", 960.0, 965.0, 955.0, 962.0)]),
                    "MOTHERSON.NS": _make_5m_df([("2026-12-14 09:35:00", 168.5, 169.5, 167.8, 168.9)]),  # Enters OPEN_T1
                }
            )
            pt.run_paper_trader(*paths, provider=provider, now_ist=datetime(2026, 12, 14, 10, 35, tzinfo=IST), **log_kw)

            # Day 2 plan drops WIPRO & MOTHERSON, refreshes TECHM entry_1 -> 952.00
            paths[0].write_text(
                json.dumps(
                    {
                        "meta": {"signal_date": "2026-12-15", "generated_at_ist": "15 Dec 2026, 04:20 PM IST"},
                        "stocks": [_sample_stock("TECHM", e1=952.0, e2=985.0, sl1=920.0, sl2=950.0, t2=1070.0, q1=6, q2=4)],
                    }
                ),
                encoding="utf-8",
            )
            port2 = pt.run_paper_trader(*paths, provider=provider, now_ist=datetime(2026, 12, 15, 9, 35, tzinfo=IST), **log_kw)
            bucket_by_sym = {b["symbol"]: b for b in port2["monitoring_bucket"]}
            self.assertNotIn("WIPRO", bucket_by_sym)  # Stale WIPRO pruned
            self.assertIn("MOTHERSON", bucket_by_sym)  # Open MOTHERSON preserved untouched
            self.assertEqual(bucket_by_sym["MOTHERSON"]["status"], "OPEN_T1")
            self.assertEqual(bucket_by_sym["TECHM"]["entry_1"], 952.0)  # Levels refreshed
            self.assertEqual(bucket_by_sym["TECHM"]["qty_1"], 6)
            self.assertIn("PLAN_PRUNED", [o["action"] for o in port2["order_history"]])

    def test_2_chronological_replay_prevents_lt_time_travel_backfill(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 4 slots filled at 09:30; WIPRO hits SL1 at 12:15; LT dipped at 09:30 (rejected) & must NOT backfill at 12:35!
            # Also HDFCLIFE triggers at 12:15 (exact exit bar -> blocked) vs 12:20 (strictly after exit -> allowed).
            stocks = [
                _sample_stock("MOTHERSON", e1=169.0, e2=175.0, sl1=161.0, sl2=168.0, t2=192.0, q1=10, q2=10),
                _sample_stock("EICHERMOT", e1=960.0, e2=990.0, sl1=928.0, sl2=957.0, t2=1070.0, q1=5, q2=5),
                _sample_stock("CIPLA", e1=1160.0, e2=1260.0, sl1=1095.0, sl2=1164.0, t2=1470.0, q1=4, q2=4),
                _sample_stock("WIPRO", e1=195.9, e2=205.95, sl1=190.05, sl2=195.0, t2=226.95, q1=20, q2=10),
                _sample_stock("LT", e1=4133.25, e2=4279.05, sl1=3988.85, sl2=4133.25, t2=4599.8, q1=1, q2=0, setup="BREAKOUT"),
                _sample_stock("HDFCLIFE", e1=600.0, e2=615.0, sl1=575.0, sl2=595.0, t2=660.0, q1=8, q2=8),
            ]
            paths = self._setup_workspace(tmp, stocks, initial_funds=60000, max_parallel=4)
            f_cfg = json.loads(paths[2].read_text(encoding="utf-8"))
            f_cfg["max_per_sector"] = 2
            paths[2].write_text(json.dumps(f_cfg), encoding="utf-8")
            log_kw = self._log_kwargs(tmp)

            df_m = _make_5m_df([("2026-12-16 09:30:00", 168.9, 169.5, 168.5, 169.1), ("2026-12-16 10:05:00", 169.0, 169.6, 168.8, 169.4), ("2026-12-16 12:15:00", 169.5, 170.0, 169.0, 169.8), ("2026-12-16 12:20:00", 169.8, 170.2, 169.4, 170.0)])
            df_t = _make_5m_df([("2026-12-16 09:30:00", 959.0, 962.0, 958.0, 960.5), ("2026-12-16 10:05:00", 959.5, 962.0, 959.0, 961.0), ("2026-12-16 12:15:00", 960.0, 962.0, 959.0, 961.0), ("2026-12-16 12:20:00", 961.0, 963.0, 960.0, 962.0)])
            df_i = _make_5m_df([("2026-12-16 09:30:00", 1159.0, 1162.0, 1158.0, 1160.5), ("2026-12-16 10:05:00", 1160.0, 1162.5, 1159.5, 1161.0), ("2026-12-16 12:15:00", 1160.0, 1163.0, 1159.0, 1161.0), ("2026-12-16 12:20:00", 1161.0, 1164.0, 1160.0, 1162.0)])
            df_w = _make_5m_df([("2026-12-16 09:30:00", 195.8, 196.2, 195.5, 196.0), ("2026-12-16 10:05:00", 194.5, 195.0, 194.0, 194.5), ("2026-12-16 12:15:00", 190.5, 190.6, 189.8, 189.9), ("2026-12-16 12:20:00", 189.9, 190.0, 189.5, 189.6)])
            df_lt = _make_5m_df([("2026-12-16 10:05:00", 4280.0, 4295.0, 4278.0, 4294.1), ("2026-12-16 12:15:00", 4300.0, 4310.0, 4298.0, 4305.0), ("2026-12-16 12:20:00", 4305.0, 4315.0, 4302.0, 4310.0)])
            df_h = _make_5m_df([("2026-12-16 09:30:00", 605.0, 608.0, 604.0, 606.0), ("2026-12-16 10:05:00", 604.0, 606.0, 603.0, 605.0), ("2026-12-16 12:15:00", 603.0, 604.0, 601.5, 602.0), ("2026-12-16 12:20:00", 600.2, 602.0, 599.0, 601.0)])

            provider = MockMarketDataProvider({
                "MOTHERSON.NS": df_m, "EICHERMOT.NS": df_t, "CIPLA.NS": df_i,
                "WIPRO.NS": df_w, "LT.NS": df_lt, "HDFCLIFE.NS": df_h,
            })

            # Run 1 at 10:35 IST: 4 slots fill, LT is REJECTED for max slots at 10:05
            port_1035 = pt.run_paper_trader(*paths, provider=provider, now_ist=datetime(2026, 12, 16, 10, 35, tzinfo=IST), **log_kw)
            self.assertEqual(port_1035["funds_summary"]["open_positions_count"], 4)
            self.assertEqual(port_1035["session_rejections"]["LT"]["reason"], "MAX_PARALLEL_TRADES")

            # Run 2 at 12:35 IST: WIPRO closes at 12:15 IST; LT MUST remain REJECTED (no 09:30 backfill);
            # HDFCLIFE enters at 12:20 IST (strictly after 12:15 exit), NOT at 12:15 IST!
            port_1235 = pt.run_paper_trader(*paths, provider=provider, now_ist=datetime(2026, 12, 16, 12, 35, tzinfo=IST), **log_kw)
            buy_orders = [o for o in port_1235["order_history"] if o["action"] == "BUY_T1"]
            self.assertNotIn("LT", [o["symbol"] for o in buy_orders])
            hdfc_buy = [o for o in buy_orders if o["symbol"] == "HDFCLIFE"]
            self.assertEqual(len(hdfc_buy), 1)
            self.assertEqual(hdfc_buy[0]["timestamp_ist"], "2026-12-16T12:20:00+05:30")

    def test_3_gap_down_guard_blocks_falling_knife(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # WIPRO case: entry_1=195.90, sl_1=190.05 -> Open=192.85 (-1.56% gap) MUST be skipped
            stocks = [_sample_stock("WIPRO", e1=195.90, e2=205.95, sl1=190.05, sl2=195.0, t2=226.95, q1=30, q2=20)]
            paths = self._setup_workspace(tmp, stocks)
            log_kw = self._log_kwargs(tmp)
            df = _make_5m_df([
                ("2026-12-16 09:30:00", 192.85, 193.06, 192.43, 192.80),
                ("2026-12-16 12:15:00", 190.51, 190.54, 189.83, 189.89),
            ])
            port = pt.run_paper_trader(
                *paths,
                provider=MockMarketDataProvider({"WIPRO.NS": df}),
                now_ist=datetime(2026, 12, 16, 12, 35, tzinfo=IST),
                **log_kw,
            )
            self.assertEqual(port["funds_summary"]["open_positions_count"], 0)
            self.assertEqual(len(port["closed_trades"]), 0)
            self.assertEqual(port["monitoring_bucket"][0]["status"], "WAITING_FOR_ENTRY")
            actions = [o["action"] for o in port["order_history"]]
            self.assertIn("ENTRY_SKIPPED_GAP_DOWN", actions)
            self.assertNotIn("BUY_T1", actions)

            logs = json.loads(log_kw["execution_logs_path"].read_text(encoding="utf-8"))
            ev = logs["runs"][0]["stock_evaluations"][0]
            self.assertEqual(ev["outcome"], "ENTRY_SKIPPED_GAP_DOWN")
            self.assertEqual(ev["fill_reason"], "GAP_DOWN_GUARD")
            self.assertEqual(ev["trigger_ohlc"]["open"], 192.85)

    def test_4_sector_cap_blocks_third_it_allows_other_sector(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stocks = [
                _sample_stock("TECHM", e1=960.0, e2=990.0, sl1=928.0, sl2=957.0, t2=1070.0, q1=5, q2=5),
                _sample_stock("WIPRO", e1=195.0, e2=205.0, sl1=190.0, sl2=195.0, t2=225.0, q1=25, q2=10),
                _sample_stock("INFY", e1=1160.0, e2=1260.0, sl1=1095.0, sl2=1164.0, t2=1470.0, q1=4, q2=4),
                _sample_stock("ICICIBANK", e1=1660.0, e2=1720.0, sl1=1600.0, sl2=1660.0, t2=1820.0, q1=3, q2=3),
            ]
            paths = self._setup_workspace(tmp, stocks, initial_funds=40000, max_parallel=4)
            funds_cfg = json.loads(paths[2].read_text(encoding="utf-8"))
            funds_cfg["max_per_sector"] = 2
            paths[2].write_text(json.dumps(funds_cfg), encoding="utf-8")
            log_kw = self._log_kwargs(tmp)

            df_t = _make_5m_df([("2026-12-16 09:30:00", 959.0, 962.0, 958.0, 960.5)])
            df_w = _make_5m_df([("2026-12-16 09:35:00", 194.8, 195.5, 194.2, 195.1)])
            df_i = _make_5m_df([("2026-12-16 09:40:00", 1159.0, 1162.0, 1158.0, 1160.5)])
            df_b = _make_5m_df([("2026-12-16 09:45:00", 1659.0, 1662.0, 1658.0, 1661.0)])

            port = pt.run_paper_trader(
                *paths,
                provider=MockMarketDataProvider({"TECHM.NS": df_t, "WIPRO.NS": df_w, "INFY.NS": df_i, "ICICIBANK.NS": df_b}),
                now_ist=datetime(2026, 12, 16, 10, 35, tzinfo=IST),
                **log_kw,
            )
            open_syms = {p["symbol"] for p in port["monitoring_bucket"] if p["status"] == "OPEN_T1"}
            self.assertEqual(open_syms, {"TECHM", "WIPRO", "ICICIBANK"})
            actions = {o["symbol"]: o["action"] for o in port["order_history"] if o["action"] != "QUEUED_READY_NOW"}
            self.assertEqual(actions["INFY"], "REJECTED_SECTOR_CAP")
            logs = json.loads(log_kw["execution_logs_path"].read_text(encoding="utf-8"))
            infy_ev = [e for e in logs["runs"][0]["stock_evaluations"] if e["symbol"] == "INFY"][0]
            self.assertEqual(infy_ev["miss_reason"], "MISSED_SECTOR_CAP")
            self.assertIn("IT 2/2", infy_ev["detail_note"])

    def test_5_intraday_exit_zero_dp_charges_and_zero_hold_days(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stocks = [_sample_stock("WIPRO", e1=195.90, e2=205.95, sl1=190.05, sl2=195.0, t2=226.95, q1=30, q2=20)]
            paths = self._setup_workspace(tmp, stocks, broker="Zerodha")
            log_kw = self._log_kwargs(tmp)
            df = _make_5m_df([
                # Normal open (within gap-down guard: 195.90 - 0.35*5.85 = 193.85; 195.50 > 193.85) + green bounce >= 195.90
                ("2026-12-16 09:30:00", 195.50, 196.10, 195.20, 196.00),
                ("2026-12-16 12:15:00", 190.50, 190.60, 189.83, 189.89),
            ])
            port = pt.run_paper_trader(
                *paths,
                provider=MockMarketDataProvider({"WIPRO.NS": df}),
                now_ist=datetime(2026, 12, 16, 12, 35, tzinfo=IST),
                **log_kw,
            )
            self.assertEqual(len(port["closed_trades"]), 1)
            tr = port["closed_trades"][0]
            self.assertEqual(tr["trade_type"], "INTRADAY")
            self.assertEqual(tr["hold_days"], 0)
            self.assertEqual(tr["sessions_held"], 0)
            self.assertEqual(tr["charges_breakdown"]["dp_charge"], 0.0)
            # Intraday STT = 0.025% of sell value (30 * 190.05 = 5701.50 -> 1.43)
            self.assertAlmostEqual(tr["charges_breakdown"]["stt"], round(0.00025 * (30 * 190.05), 2), delta=0.02)

            log_txt = (log_kw["logs_dir"] / "2026-12-16.log").read_text(encoding="utf-8")
            self.assertIn("Slots=0/4", log_txt)
            self.assertIn("Setup=RETEST (IT)", log_txt)
            self.assertIn("Reason=SL_WICK", log_txt)

    def test_6_two_step_dip_bounce_and_dip_failed_sl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stocks = [
                _sample_stock("BOUNCE", e1=100.0, e2=106.0, sl1=95.0, sl2=101.0, t2=120.0, q1=40, q2=40),
                _sample_stock("SLIDE", e1=100.0, e2=106.0, sl1=95.0, sl2=101.0, t2=120.0, q1=40, q2=40),
            ]
            paths = self._setup_workspace(tmp, stocks, max_parallel=3)
            log_kw = self._log_kwargs(tmp)
            # BOUNCE touches E1 with a falling RED bar at 09:35 (no blind buy!), then reclaims GREEN >= 99.8 at 10:00
            df_b = _make_5m_df([
                ("2026-12-16 09:35:00", 100.8, 100.9, 99.6, 99.7),
                ("2026-12-16 09:40:00", 99.7, 99.9, 99.4, 99.5),
                ("2026-12-16 10:00:00", 99.5, 100.3, 99.4, 100.1),
            ])
            # SLIDE touches E1 red at 09:35, then pierces SL1 (95.0) at 09:45 -> DIP_FAILED_SL
            df_s = _make_5m_df([
                ("2026-12-16 09:35:00", 100.8, 100.9, 99.6, 99.7),
                ("2026-12-16 09:45:00", 98.0, 98.2, 94.8, 95.2),
                ("2026-12-16 10:00:00", 95.2, 101.0, 95.0, 100.5),  # Already skipped for the day!
            ])
            port = pt.run_paper_trader(
                *paths,
                provider=MockMarketDataProvider({"BOUNCE.NS": df_b, "SLIDE.NS": df_s}),
                now_ist=datetime(2026, 12, 16, 10, 35, tzinfo=IST),
                **log_kw,
            )
            buys = [o for o in port["order_history"] if o["action"] == "BUY_T1"]
            self.assertEqual([b["symbol"] for b in buys], ["BOUNCE"])
            self.assertEqual(buys[0]["timestamp_ist"], "2026-12-16T10:00:00+05:30")
            self.assertEqual(buys[0]["fill_reason"], "DIP_BOUNCE_CONFIRMED")
            self.assertIn("ENTRY_SKIPPED_DIP_FAILED_SL", [o["action"] for o in port["order_history"] if o["symbol"] == "SLIDE"])

    def test_7_breakout_10am_and_top35_range_filter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stocks = [_sample_stock("BRK", e1=100.0, e2=110.0, sl1=95.0, sl2=105.0, t2=125.0, q1=0, q2=0, setup="BREAKOUT")]
            stocks[0]["sizing"]["pure_breakout"]["qty"] = 40
            paths = self._setup_workspace(tmp, stocks, max_parallel=3)
            log_kw = self._log_kwargs(tmp)
            df = _make_5m_df([
                # 09:45 before 10:00 IST -> ignored even though strong green close >= 110
                ("2026-12-16 09:45:00", 109.0, 111.5, 108.5, 111.2),
                # 10:15 after 10:00 IST, but weak upper wick: (110.2 - 109.0) / (114.0 - 109.0) = 24% < 65% -> ignored
                ("2026-12-16 10:15:00", 109.5, 114.0, 109.0, 110.2),
                # 10:30 top-35% green close: (112.0 - 109.5) / (112.5 - 109.5) = 83% >= 65% -> filled!
                ("2026-12-16 10:30:00", 109.6, 112.5, 109.5, 112.0),
            ])
            port = pt.run_paper_trader(
                *paths,
                provider=MockMarketDataProvider({"BRK.NS": df}),
                now_ist=datetime(2026, 12, 16, 10, 35, tzinfo=IST),
                **log_kw,
            )
            buys = [o for o in port["order_history"] if o["action"] == "BUY_T1"]
            self.assertEqual(len(buys), 1)
            self.assertEqual(buys[0]["timestamp_ist"], "2026-12-16T10:30:00+05:30")
            self.assertEqual(buys[0]["fill_reason"], "BREAKOUT_CLOSE")

    def test_8_tiered_market_regime_throttle_and_rs_gate(self) -> None:
        # PULLBACK: blocks RETEST, blocks weak-RS BREAKOUT, allows strong-RS BREAKOUT, caps at 2 slots
        with tempfile.TemporaryDirectory() as tmp:
            st_retest = _sample_stock("RETESTER", e1=100.0, e2=106.0, sl1=95.0, sl2=101.0, t2=120.0, q1=40, q2=40, setup="RETEST")
            st_bo_strong = _sample_stock("STRONGBO", e1=100.0, e2=110.0, sl1=95.0, sl2=105.0, t2=125.0, q1=0, q2=0, setup="BREAKOUT")
            st_bo_strong["sizing"]["pure_breakout"]["qty"] = 40
            st_bo_strong["return_10d_pct"] = 5.0
            st_bo_strong["ema_50"] = 104.0
            st_bo_strong["rs_outperforms_nifty"] = True

            st_bo_weak = _sample_stock("WEAKBO", e1=100.0, e2=110.0, sl1=95.0, sl2=105.0, t2=125.0, q1=0, q2=0, setup="BREAKOUT")
            st_bo_weak["sizing"]["pure_breakout"]["qty"] = 40
            st_bo_weak["return_10d_pct"] = -2.0
            st_bo_weak["ema_50"] = 104.0
            st_bo_weak["rs_outperforms_nifty"] = False

            paths = self._setup_workspace(tmp, [st_retest, st_bo_strong, st_bo_weak], max_parallel=3)
            plan = json.loads(paths[0].read_text(encoding="utf-8"))
            plan["market_regime"] = {"regime": "PULLBACK", "nifty_10d_return_pct": 0.5, "effective_max_slots": 2}
            paths[0].write_text(json.dumps(plan), encoding="utf-8")

            provider = MockMarketDataProvider({
                "RETESTER.NS": _make_5m_df([("2026-12-16 09:35:00", 100.2, 101.0, 99.5, 100.8)]),
                "STRONGBO.NS": _make_5m_df([("2026-12-16 10:15:00", 109.5, 112.0, 109.0, 111.5)]),
                "WEAKBO.NS": _make_5m_df([("2026-12-16 10:15:00", 109.5, 112.0, 109.0, 111.5)]),
            })
            port = pt.run_paper_trader(*paths, provider=provider, now_ist=datetime(2026, 12, 16, 10, 35, tzinfo=IST), **self._log_kwargs(tmp))
            open_syms = {p["symbol"] for p in port["monitoring_bucket"] if p["status"] == "OPEN_T1"}
            self.assertEqual(open_syms, {"STRONGBO"})
            self.assertEqual(port["funds_summary"]["effective_max_parallel_trades"], 2)
            self.assertEqual(port["session_rejections"]["RETESTER"]["reason"], "MARKET_REGIME")
            self.assertEqual(port["session_rejections"]["WEAKBO"]["reason"], "MARKET_REGIME")

        # BEARISH: pauses all new entries while managing/closing an existing open position
        with tempfile.TemporaryDirectory() as tmp2:
            st_new = _sample_stock("NEWBO", e1=100.0, e2=110.0, sl1=95.0, sl2=105.0, t2=125.0, q1=0, q2=0, setup="BREAKOUT")
            st_new["sizing"]["pure_breakout"]["qty"] = 40
            paths2 = self._setup_workspace(tmp2, [st_new], max_parallel=3)
            plan2 = json.loads(paths2[0].read_text(encoding="utf-8"))
            plan2["market_regime"] = {"regime": "BEARISH", "nifty_10d_return_pct": -3.5, "effective_max_slots": 0}
            paths2[0].write_text(json.dumps(plan2), encoding="utf-8")
            port2 = pt.run_paper_trader(
                *paths2,
                provider=MockMarketDataProvider({"NEWBO.NS": _make_5m_df([("2026-12-16 10:15:00", 109.5, 112.0, 109.0, 111.5)])}),
                now_ist=datetime(2026, 12, 16, 10, 35, tzinfo=IST),
                **self._log_kwargs(tmp2),
            )
            self.assertEqual(port2["funds_summary"]["open_positions_count"], 0)
            self.assertEqual(port2["session_rejections"]["NEWBO"]["reason"], "MARKET_REGIME")

    def test_9_0915_sl_wick_protection_vs_catastrophe_gap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stocks = [
                _sample_stock("WICKSAFE", e1=100.0, e2=106.0, sl1=95.0, sl2=101.0, t2=120.0, q1=40, q2=40),
                _sample_stock("GAPCRUSH", e1=100.0, e2=106.0, sl1=95.0, sl2=101.0, t2=120.0, q1=40, q2=40),
            ]
            stocks[0]["industry"] = "IT"
            stocks[1]["industry"] = "Banking"
            paths = self._setup_workspace(tmp, stocks, max_parallel=3)
            # Day 1: both enter at 09:35; Day 2 09:15: WICKSAFE wicks to 94.0 (> 0.975*95=92.625) and recovers;
            # GAPCRUSH opens at 92.8 (<= 0.98*95=93.10) -> triggers SL_CATASTROPHE_GAP
            provider = MockMarketDataProvider({
                "WICKSAFE.NS": _make_5m_df([
                    ("2026-12-15 09:35:00", 100.2, 101.0, 99.5, 100.8),
                    ("2026-12-16 09:15:00", 98.0, 98.5, 94.0, 97.5),
                    ("2026-12-16 09:35:00", 97.5, 99.0, 96.5, 98.5),
                ]),
                "GAPCRUSH.NS": _make_5m_df([
                    ("2026-12-15 09:35:00", 100.2, 101.0, 99.5, 100.8),
                    ("2026-12-16 09:15:00", 92.8, 93.5, 92.5, 93.0),
                ]),
            })
            port = pt.run_paper_trader(*paths, provider=provider, now_ist=datetime(2026, 12, 16, 9, 45, tzinfo=IST), **self._log_kwargs(tmp))
            open_syms = [p["symbol"] for p in port["monitoring_bucket"] if p["status"] == "OPEN_T1"]
            self.assertEqual(open_syms, ["WICKSAFE"])
            self.assertEqual(len(port["closed_trades"]), 1)
            self.assertEqual(port["closed_trades"][0]["symbol"], "GAPCRUSH")
            self.assertEqual(port["closed_trades"][0]["fill_reason"], "SL_CATASTROPHE_GAP")


if __name__ == "__main__":
    unittest.main()
