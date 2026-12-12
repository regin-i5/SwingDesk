#!/usr/bin/env python3
"""Unit tests for deterministic quant, charge, sizing, GTT, and safety logic."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import update_signals as us


def _make_sample_df(start_price: float = 150.0, days: int = 252) -> pd.DataFrame:
    dates = pd.date_range("2025-12-01", periods=days, freq="B")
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


class TestQuantEngine(unittest.TestCase):
    def test_zerodha_vs_upstox_charges(self) -> None:
        buys = [(50, 100.0)]  # ₹5,000
        sells = [(50, 110.0)]  # ₹5,500, turnover = ₹10,500
        z = us.calculate_delivery_charges(buys, sells, "Zerodha", sell_days=1)
        u = us.calculate_delivery_charges(buys, sells, "Upstox", sell_days=1)

        self.assertEqual(z["brokerage"], 0.0)
        self.assertEqual(z["dp_charge"], 15.34)
        self.assertEqual(z["stt"], round(0.001 * 5000 + 0.001 * 5500, 2))
        self.assertEqual(z["stamp_duty"], round(0.00015 * 5000, 2))

        self.assertEqual(u["brokerage"], 40.0)  # 2 orders * ₹20
        self.assertEqual(u["dp_charge"], 23.60)
        self.assertGreater(u["total_charges"], z["total_charges"])

    def test_position_sizing_never_exceeds_capital_or_risk(self) -> None:
        df = _make_sample_df(start_price=180.0)
        ind = us.compute_indicators(df)
        levels = us.compute_trade_levels(ind)

        for broker in ("Zerodha", "Upstox"):
            sizing = us.compute_position_sizing(levels, capital_inr=10000.0, max_net_risk_inr=500.0, broker=broker)
            for key in ("two_tranche", "single_shot_dip", "pure_breakout"):
                s = sizing[key]
                self.assertLessEqual(s["capital_deployed"], 10000.0)
                self.assertLessEqual(s["worst_case_net_loss"], 500.0)

    def test_expensive_stock_handles_zero_qty_cleanly(self) -> None:
        levels = {
            "sl_1": 10800.0,
            "sl_2": 11100.0,
            "entry_1": 11200.0,
            "entry_2": 11600.0,
            "target_1": 12200.0,
            "target_2": 12800.0,
        }
        sizing = us.compute_position_sizing(levels, capital_inr=10000.0, max_net_risk_inr=500.0, broker="Zerodha")
        self.assertEqual(sizing["two_tranche"]["total_qty"], 0)
        self.assertEqual(sizing["single_shot_dip"]["qty"], 0)
        self.assertEqual(sizing["pure_breakout"]["qty"], 0)

    def test_gtt_trigger_limit_and_tick_alignment(self) -> None:
        levels = {
            "sl_1": 141.35,
            "sl_2": 146.50,
            "entry_1": 148.00,
            "entry_2": 154.25,
            "target_1": 162.80,
            "target_2": 170.45,
        }
        sizing = us.compute_position_sizing(levels, capital_inr=10000.0, max_net_risk_inr=500.0, broker="Zerodha")
        gtt = us.compute_gtt_orders(levels, sizing)

        self.assertGreater(gtt["entry_1"]["limit"], gtt["entry_1"]["trigger"])
        self.assertGreater(gtt["entry_2"]["limit"], gtt["entry_2"]["trigger"])
        self.assertLess(gtt["sl_1"]["limit"], gtt["sl_1"]["trigger"])
        self.assertLess(gtt["final_oco_sell"]["target_limit"], gtt["final_oco_sell"]["target_trigger"])
        self.assertLess(gtt["final_oco_sell"]["sl_limit"], gtt["final_oco_sell"]["sl_trigger"])

        for val in (
            gtt["entry_1"]["trigger"],
            gtt["entry_1"]["limit"],
            gtt["sl_1"]["trigger"],
            gtt["sl_1"]["limit"],
            gtt["entry_2"]["trigger"],
            gtt["entry_2"]["limit"],
        ):
            self.assertAlmostEqual((val * 20) % 1, 0.0, places=5)

    def test_optional_levels_override(self) -> None:
        df = _make_sample_df(start_price=200.0)
        ind = us.compute_indicators(df)
        overrides = {
            "weekly_support": 185.0,
            "entry_1": 192.5,
            "sl_1": 184.0,
            "target_2": 240.0,
        }
        levels = us.compute_trade_levels(ind, overrides=overrides)
        self.assertEqual(levels["sr_lines"]["weekly_support"], 185.0)
        self.assertEqual(levels["entry_1"], 192.5)
        self.assertEqual(levels["sl_1"], 184.0)
        self.assertEqual(levels["target_2"], 240.0)
        self.assertTrue(levels["sr_lines"]["has_manual_overrides"])

    def test_yahoo_error_does_not_overwrite_existing_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cfg_path = tmp_dir / "config.json"
            out_path = tmp_dir / "swing_plan.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "watchlist": ["MOTHERSON.NS"],
                        "capital_inr": 10000,
                        "max_net_risk_inr": 500,
                        "broker": "Zerodha",
                    }
                ),
                encoding="utf-8",
            )
            sentinel = '{"preserved": true}'
            out_path.write_text(sentinel, encoding="utf-8")

            with patch.object(us, "fetch_ohlcv", side_effect=us.YahooFinanceFetchError("Network down")):
                with self.assertRaises(us.YahooFinanceFetchError):
                    us.run_pipeline(config_path=cfg_path, output_path=out_path, skip_ai=True)

            self.assertEqual(out_path.read_text(encoding="utf-8"), sentinel)


if __name__ == "__main__":
    unittest.main()
