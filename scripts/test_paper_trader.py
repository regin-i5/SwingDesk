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
                # 11:20 hits Target 2 (High >= 120)
                ("2026-12-14 11:20:00", 118.0, 121.0, 117.5, 119.5),
            ])
            provider = MockMarketDataProvider({"TESTA.NS": df})
            now = datetime(2026, 12, 14, 11, 35, tzinfo=IST)
            port = pt.run_paper_trader(*paths, provider=provider, now_ist=now, **self._log_kwargs(tmp))

            actions = [o["action"] for o in port["order_history"]]
            self.assertEqual(
                actions,
                ["QUEUED_READY_NOW", "BUY_T1", "BUY_T2", "MODIFY_SL_TO_SL2", "SELL_TARGET2"],
            )
            self.assertEqual(len(port["closed_trades"]), 1)
            trade = port["closed_trades"][0]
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
                ("2026-12-14 09:35:00", 101.0, 101.5, 99.5, 100.5),
                ("2026-12-14 10:15:00", 105.0, 107.0, 104.5, 106.5),
            ])
            df_two = _make_5m_df([
                ("2026-12-14 09:40:00", 101.0, 101.5, 99.5, 100.5),
            ])
            df_three = _make_5m_df([
                ("2026-12-14 09:45:00", 101.0, 101.5, 99.5, 100.5),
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

    def test_7_session_timestop_and_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stocks = [_sample_stock("TIME", e1=100.0, e2=110.0, sl1=95.0, sl2=101.0, t2=125.0, q1=40, q2=40)]
            paths = self._setup_workspace(tmp, stocks)
            rows = [("2026-12-14 09:35:00", 101.0, 102.0, 99.5, 100.5)]
            # Add 7 subsequent trading sessions below Entry 2 and above SL 1
            for d in ("15", "16", "17", "18", "21", "22", "23"):
                rows.append((f"2026-12-{d} 15:20:00", 102.0, 104.0, 101.0, 103.0))
            df = _make_5m_df(rows)
            provider = MockMarketDataProvider({"TIME.NS": df})
            now = datetime(2026, 12, 23, 15, 35, tzinfo=IST)

            # Dry run should not create portfolio_path
            port_dry = pt.run_paper_trader(*paths, provider=provider, now_ist=now, dry_run=True)
            self.assertFalse(paths[4].exists())
            self.assertEqual(port_dry["closed_trades"][0]["exit_reason"], "SELL_TIMESTOP")

    def test_profit_vault_separation_vs_reinvest_toggle(self) -> None:
        # Target 2 profit ~ +₹680 net on 50 shares * (114.60 - 100.00) - charges (~₹50) = +₹680
        with tempfile.TemporaryDirectory() as tmp:
            stocks = [_sample_stock("VAULT", e1=100.0, e2=106.0, sl1=95.0, sl2=101.0, t2=114.60, q1=50, q2=0, setup="RETEST")]
            df = _make_5m_df([
                ("2026-12-14 09:35:00", 101.0, 102.0, 99.5, 101.0),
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
                ("2026-12-14 09:35:00", 101.0, 102.0, 99.50, 100.50),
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
                return _make_5m_df([("2026-12-14 09:35:00", 101.0, 102.0, 99.5, 101.0)])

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


if __name__ == "__main__":
    unittest.main()
