#!/usr/bin/env python3
"""Unit tests for Stage 1 trendline scanner & Stage 2 sizing/charges/safety logic."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import trendline_scanner as ts
import update_signals as us


def _make_sample_df(start_price: float = 150.0, days: int = 400) -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=days, freq="B")
    rng = np.random.default_rng(42)
    returns = rng.normal(0.0008, 0.015, size=days)
    close = start_price * np.cumprod(1.0 + returns)
    high = close * (1.0 + rng.uniform(0.004, 0.02, size=days))
    low = close * (1.0 - rng.uniform(0.004, 0.02, size=days))
    open_ = close * (1.0 + rng.uniform(-0.008, 0.008, size=days))
    vol = rng.integers(300_000, 1_500_000, size=days)
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol},
        index=dates,
    )


class TestTrendlineScannerV2(unittest.TestCase):
    def test_nifty100_json_exists_and_valid(self) -> None:
        items = ts.load_nifty100_universe(ts.DEFAULT_NIFTY100_PATH)
        self.assertGreaterEqual(len(items), 95)
        self.assertTrue(all(x["ticker"].endswith(".NS") for x in items))

    def test_zerodha_vs_upstox_charges(self) -> None:
        buys = [(50, 100.0)]
        sells = [(50, 110.0)]
        z = ts.calculate_delivery_charges(buys, sells, "Zerodha", sell_days=1)
        u = ts.calculate_delivery_charges(buys, sells, "Upstox", sell_days=1)
        self.assertEqual(z["brokerage"], 0.0)
        self.assertEqual(z["dp_charge"], 15.34)
        self.assertEqual(u["brokerage"], 40.0)
        self.assertEqual(u["dp_charge"], 23.60)
        self.assertGreater(u["total_charges"], z["total_charges"])

    def test_position_sizing_never_exceeds_capital_or_risk(self) -> None:
        df = _make_sample_df(start_price=180.0)
        ind = ts.compute_indicators(df)
        tl = ts.detect_multitimeframe_trendlines(df)
        ev = ts.detect_setup_events(df, ind, tl)
        levels = ts.compute_trade_levels(ind, tl, ev)

        for broker in ("Zerodha", "Upstox"):
            sizing = ts.compute_position_sizing(levels, capital_inr=10000.0, max_net_risk_inr=500.0, broker=broker)
            for key in ("two_tranche", "single_shot_dip", "pure_breakout"):
                self.assertLessEqual(sizing[key]["capital_deployed"], 10000.0)
                self.assertLessEqual(sizing[key]["worst_case_net_loss"], 500.0)

    def test_gtt_trigger_limit_and_tick_alignment(self) -> None:
        levels = {
            "sl_1": 141.35,
            "sl_2": 146.50,
            "entry_1": 148.00,
            "entry_2": 154.25,
            "target_1": 162.80,
            "target_2": 170.45,
        }
        sizing = ts.compute_position_sizing(levels, capital_inr=10000.0, max_net_risk_inr=500.0, broker="Zerodha")
        gtt = ts.compute_gtt_orders(levels, sizing)
        self.assertGreater(gtt["entry_1"]["limit"], gtt["entry_1"]["trigger"])
        self.assertGreater(gtt["entry_2"]["limit"], gtt["entry_2"]["trigger"])
        self.assertLess(gtt["sl_1"]["limit"], gtt["sl_1"]["trigger"])
        self.assertLess(gtt["final_oco_sell"]["target_limit"], gtt["final_oco_sell"]["target_trigger"])
        self.assertLess(gtt["final_oco_sell"]["sl_limit"], gtt["final_oco_sell"]["sl_trigger"])

    def test_multitimeframe_trendlines_and_breakout_detection(self) -> None:
        # Construct deterministic 400-day uptrend with resistance ceiling at 200 and breakout on final day
        dates = pd.date_range("2025-01-01", periods=400, freq="B")
        base = np.linspace(140.0, 196.0, 400)
        # Create clear swing peaks touching 200 without exceeding it until final bar
        high = base + 2.0
        low = base - 2.5
        open_ = base - 0.5
        close = base + 0.3
        for idx in (100, 220, 340, 370):
            high[idx] = 200.0
            close[idx] = 198.5
            open_[idx] = 197.0
        vol = np.full(400, 500_000.0)
        # Breakout bar on day 399
        open_[-1] = 199.0
        close[-1] = 202.0
        high[-1] = 203.0
        low[-1] = 198.5
        vol[-1] = 900_000.0  # 1.8x 20D avg

        df = pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol}, index=dates)
        ind = ts.compute_indicators(df)
        tl = ts.detect_multitimeframe_trendlines(df)
        events = ts.detect_setup_events(df, ind, tl)
        self.assertTrue(any(v is not None for v in tl.values()))
        self.assertTrue(any(e["setup_type"] == "BREAKOUT" for e in events))

    def test_yahoo_error_does_not_overwrite_existing_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg_path = tmp_dir / "config.json"
            n100_path = tmp_dir / "nifty100.json"
            out_path = tmp_dir / "swing_plan.json"
            charts_dir = tmp_dir / "charts"

            cfg_path.write_text(
                json.dumps({"capital_inr": 10000, "max_net_risk_inr": 500, "broker": "Zerodha"}),
                encoding="utf-8",
            )
            n100_path.write_text(
                json.dumps([{"ticker": "MOTHERSON.NS", "symbol": "MOTHERSON", "name": "Motherson", "industry": "Auto"}]),
                encoding="utf-8",
            )
            sentinel = '{"preserved": true}'
            out_path.write_text(sentinel, encoding="utf-8")

            with patch.object(ts, "fetch_bulk_ohlcv", side_effect=ts.YahooFinanceFetchError("Network down")):
                with self.assertRaises(ts.YahooFinanceFetchError):
                    us.run_pipeline(
                        config_path=cfg_path,
                        nifty100_path=n100_path,
                        output_path=out_path,
                        charts_dir=charts_dir,
                        skip_ai=True,
                    )

            self.assertEqual(out_path.read_text(encoding="utf-8"), sentinel)

    def test_history_snapshot_and_index_ordering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            hist_dir = Path(tmp) / "history"
            base_payload = {
                "meta": {
                    "generated_at_ist": "11 Dec 2026, 04:15 PM IST",
                    "scan_summary": {
                        "summary_text": "Scanned 100 stocks → 6 Shortlisted → 2 READY NOW",
                        "ready_now_count": 2,
                        "shortlisted_count": 6,
                    },
                },
                "stocks": [
                    {"symbol": "INDIGO", "ai_analysis": {"verdict": "READY NOW"}},
                    {"symbol": "INFY", "ai_analysis": {"verdict": "WAIT FOR BREAKOUT"}},
                ],
            }
            us._write_history_snapshot(hist_dir, "2026-12-10", base_payload)
            us._write_history_snapshot(hist_dir, "2026-12-11", base_payload)
            # Re-writing same date must deduplicate
            us._write_history_snapshot(hist_dir, "2026-12-11", base_payload)

            self.assertTrue((hist_dir / "2026-12-10.json").is_file())
            self.assertTrue((hist_dir / "2026-12-11.json").is_file())
            idx = json.loads((hist_dir / "index.json").read_text(encoding="utf-8"))
            self.assertEqual([d["date"] for d in idx["dates"]], ["2026-12-11", "2026-12-10"])
            self.assertEqual(idx["dates"][0]["ready_symbols"], ["INDIGO"])

    def test_fallback_audit_includes_verdict_reason(self) -> None:
        df = _make_sample_df(start_price=150.0)
        ind = ts.compute_indicators(df)
        cand = {
            "symbol": "TEST",
            "indicators": ind,
            "levels": {"entry_1": 148.0, "entry_2": 154.0, "sl_1": 142.0, "target_2": 170.0},
            "primary_setup": "RETEST",
            "best_rr": 3.2,
        }
        audit = us._fallback_visual_audit(cand, "unit-test")
        self.assertTrue(audit["verdict_reason"])
        self.assertIn("READY NOW", audit["verdict_reason"])


if __name__ == "__main__":
    unittest.main()
